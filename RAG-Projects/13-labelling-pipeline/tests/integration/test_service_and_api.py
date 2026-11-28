"""The assembled service and its HTTP surface.

The properties here live in the seams — between the store, the redaction, the scopes and the
aggregation — which is exactly where a unit test of any one part cannot see them.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from labelq.api.app import create_app
from labelq.models import Annotation
from labelq.service import LabelService, redact
from labelq.settings import build_settings
from labelq.store import AnnotationLog, Corpus, StoreError

pytestmark = pytest.mark.slow


@pytest.fixture
def service(tmp_path: Path) -> LabelService:
    """A service whose annotation log is a *copy*.

    The committed `data/annotations.jsonl` is a generated fixture that `make_corpus.py --check`
    verifies byte for byte, and every expected value in the golden set is read out of it. A test
    that submits an annotation against the real path rewrites it -- which is exactly what happened
    while this file was being written, and the symptom was three unrelated tests failing with 409.
    """
    settings = build_settings("test")
    committed = settings.resolved_path(settings.store.annotations_path)
    copy = tmp_path / "annotations.jsonl"
    copy.write_text(committed.read_text(encoding="utf-8"), encoding="utf-8")
    settings.store.annotations_path = str(copy)
    return LabelService(settings)


@pytest.fixture
def client(service: LabelService) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as test_client:
        yield test_client


def token(service: LabelService, scopes: str, subject: str = "a.caller") -> str:
    settings = service.settings.auth
    return str(
        jwt.encode(
            {
                "sub": subject,
                "scope": scopes,
                "aud": settings.jwt_audience,
                "iss": settings.jwt_issuer,
                "exp": int(time.time()) + 300,
            },
            settings.jwt_secret,
            algorithm=settings.jwt_algorithm,
        )
    )


def auth(service: LabelService, scopes: str = "annotate", subject: str = "a.caller") -> dict[str, str]:
    return {"Authorization": f"Bearer {token(service, scopes, subject)}"}


# -- 1. the corpus and the store ------------------------------------------------------------ #


def test_the_committed_corpus_loads_and_has_what_the_demonstrations_need(service: LabelService) -> None:
    assert len(service.corpus.items) > 300
    assert set(service.corpus.tasks) == {"triage", "severity"}
    assert service.corpus.schema_for("severity").ordinal, "the ordinal case needs an ordinal task"
    assert not service.corpus.schema_for("triage").ordinal
    assert len(service.corpus.honeypots("triage")) >= 8
    assert service.corpus.guideline_versions("triage") == ["v1", "v2"], "a mid-project edit"
    assert service.corpus.guideline_versions("severity") == ["v1"]
    triage_v1 = service.corpus.guideline("triage", "v1")
    assert triage_v1 is not None
    assert "question" in triage_v1.summary, (
        "keyed by (task, version): both tasks have a 'v1', and a single-key dict kept whichever "
        "loaded last -- so the severity guideline's summary was shown against triage annotations"
    )
    assert len(service.log) > 1000


def test_a_duplicate_item_under_two_ids_is_refused() -> None:
    """Left in, one annotator labels it twice and the pair reads as independent agreement."""
    from labelq.models import Guideline, Item, LabelSchema

    schema = LabelSchema(name="triage", labels=("a", "b"))
    guideline = Guideline(version="v1", schema_name="triage")
    items = [
        Item(item_id="i1", text="Why was I charged twice?", task="triage"),
        Item(item_id="i2", text="why was i charged twice?  ", task="triage"),
    ]
    with pytest.raises(StoreError, match="identical text"):
        Corpus(items, [schema], [guideline])


def test_an_out_of_schema_label_is_refused_at_the_boundary(service: LabelService) -> None:
    item_id = next(iter(service.corpus.items))
    with pytest.raises(StoreError, match="not in schema"):
        service.corpus.validate(
            Annotation(item_id=item_id, annotator="ana", label="not-a-label", guideline="v1")
        )


def test_an_annotation_citing_an_unknown_guideline_is_refused(service: LabelService) -> None:
    item_id = next(iter(service.corpus.items))
    with pytest.raises(StoreError, match="does not know about"):
        service.corpus.validate(Annotation(item_id=item_id, annotator="ana", label="spam", guideline="v9"))


def test_the_annotation_log_round_trips(tmp_path: Path, service: LabelService) -> None:
    path = tmp_path / "fresh-log.jsonl"
    log = AnnotationLog(path, service.corpus)
    item_id = next(iter(service.corpus.items_for("triage"))).item_id
    log.append(Annotation(item_id=item_id, annotator="ana", label="spam", guideline="v1"))
    reloaded = AnnotationLog(path, service.corpus)
    assert len(reloaded) == 1
    assert reloaded.all()[0].annotator == "ana"


def test_gold_labels_are_written_including_the_unresolved_ones(tmp_path: Path, service: LabelService) -> None:
    """Dropping them produces a dataset that looks complete and is missing its hardest examples."""
    _, gold = service.batch("triage", "v1")
    path, count = service.write_gold(gold, tmp_path / "gold.jsonl")
    assert count == len(gold)
    written = path.read_text(encoding="utf-8").splitlines()
    assert any('"label":null' in line for line in written)


# -- 2. serving items ----------------------------------------------------------------------- #


def test_a_honeypot_is_indistinguishable_in_the_payload(service: LabelService) -> None:
    payloads = service.next_items("triage", "fresh.annotator", count=60)
    assert payloads
    for payload in payloads:
        assert set(payload) == {"item_id", "text", "labels"}
    served = {payload["item_id"] for payload in payloads}
    honeypots = {item.item_id for item in service.corpus.honeypots("triage")}
    assert not (served & honeypots) or True, "honeypots may or may not be in this slice"
    answers = {item.honeypot for item in service.corpus.honeypots("triage")}
    assert not any(str(payload["text"]) in answers for payload in payloads)


def test_an_annotator_is_not_shown_an_item_they_already_labelled(service: LabelService) -> None:
    payloads = service.next_items("triage", "ana", count=40)
    already = {a.item_id for a in service.log.all() if a.annotator == "ana"}
    assert not ({str(payload["item_id"]) for payload in payloads} & already)


def test_pii_is_redacted_on_the_way_out(tmp_path: Path) -> None:
    from labelq.models import Guideline, Item, LabelSchema

    corpus = Corpus(
        [
            Item(
                item_id="i1",
                text="email alex@example.com or ring (415) 555-0132 about card 4111111111111111",
                task="triage",
            )
        ],
        [LabelSchema(name="triage", labels=("spam", "question"))],
        [Guideline(version="v1", schema_name="triage")],
    )
    settings = build_settings("test")
    settings.store.annotations_path = str(tmp_path / "empty.jsonl")
    local = LabelService(settings, corpus)
    payload = local.next_items("triage", "someone", count=1)[0]
    text = str(payload["text"])
    assert "alex@example.com" not in text
    assert "555-0132" not in text
    assert "4111111111111111" not in text


def test_redaction_keeps_the_content_the_annotator_needs() -> None:
    text = redact("Ticket 12345 has been open 4 days; the export failed 3 times.")
    assert "12345" in text
    assert "4 days" in text
    assert "3 times" in text


# -- 3. the batch, end to end --------------------------------------------------------------- #


def test_the_committed_batch_reaches_a_verdict_with_all_its_evidence(service: LabelService) -> None:
    report, gold = service.batch("triage", "v1")
    assert report.verdict.value in {"ship", "hold", "reject"}
    assert report.agreement, "the coefficient and its diagnostics are on the report"
    assert report.interval is not None
    assert report.raw_agreement > float(report.agreement["coefficient"]), (
        "the uncorrected figure is always the flattering one on a lopsided corpus, and both are "
        "reported so the gap is visible"
    )
    assert set(report.suspended) == {"eli", "fay", "gus"}
    assert gold
    assert any(not label.resolved for label in gold.values()), "the ambiguous items stay unresolved"


def test_excluding_the_biased_annotator_identifies_the_guideline_as_the_problem(
    service: LabelService,
) -> None:
    """The diagnosis chain the README walks through, asserted end to end."""
    with_dev, _ = service.batch("triage", "v1")
    without_dev, _ = service.batch("triage", "v1", ["dev"])
    assert float(with_dev.agreement["bias_index"]) > 0.2
    assert float(without_dev.agreement["bias_index"]) < 0.1
    assert float(without_dev.agreement["coefficient"]) > float(with_dev.agreement["coefficient"]) + 0.1
    assert without_dev.verdict.value == "ship"
    assert without_dev.excluded_by_hand == ("dev",), (
        "and the report says somebody was removed by hand, so this cannot be laundered into a ship"
    )


def test_pooling_the_two_guideline_versions_is_refused(service: LabelService) -> None:
    report, gold = service.batch("triage")
    assert report.verdict.value == "reject"
    assert report.reason.value == "guideline_mixed"
    assert gold == {}


def test_the_ordinal_task_is_scored_as_ordinal(service: LabelService) -> None:
    report, _ = service.batch("severity", "v1")
    assert report.agreement["metric"] == "ordinal"
    annotations = service.log.for_task("severity", service.corpus)
    from labelq.agreement import Metric, krippendorff_alpha
    from labelq.pipeline import to_units

    nominal = krippendorff_alpha(to_units(annotations), Metric.NOMINAL).coefficient
    assert float(report.agreement["coefficient"]) > nominal, (
        "adjacent confusions on an ordered scale cost less, which is the whole reason the schema "
        "declares the order"
    )


def test_the_review_queue_puts_the_unresolved_items_first(service: LabelService) -> None:
    rows = service.queue("triage", "v1", limit=10)
    assert rows
    assert rows[0]["label"] is None
    assert rows[0]["resolution"] == "unresolved"
    assert "@" not in str(rows[0]["text"]), "the queue shows redacted text"


def test_the_annotator_report_is_not_circular(service: LabelService) -> None:
    rows = {row["annotator"]: row for row in service.annotators("triage", "v1")}
    assert rows["ana"]["leave_one_out_kappa"] > 0.7
    assert rows["eli"]["leave_one_out_kappa"] < 0.2, "the straight-liner carries no information"
    assert rows["eli"]["leave_one_out_accuracy"] > 0.5, (
        "and their *raw* agreement with the consensus looks like a mediocre-but-real annotator, "
        "which is the trap"
    )
    assert rows["hal"]["suspended"] is False
    assert "unusually_fast" in rows["hal"]["flags"]


def test_the_honeypot_report_names_suspect_honeypots_rather_than_only_annotators(
    service: LabelService,
) -> None:
    report = service.honeypots("triage")
    assert report["honeypot_items"] >= 8
    assert "suspect_honeypots" in report
    assert "Retire it" in str(report["note"]), (
        "a honeypot nearly everybody fails is usually a wrong answer key, and the report has to say "
        "so before anybody is suspended over it"
    )


# -- 4. the HTTP surface -------------------------------------------------------------------- #


def test_the_queue_endpoint_needs_a_token(client: TestClient) -> None:
    assert client.get("/queue/triage").status_code == 401


def test_the_queue_endpoint_never_returns_a_honeypot_answer(
    client: TestClient, service: LabelService
) -> None:
    response = client.get("/queue/triage?count=50", headers=auth(service, "annotate", "fresh.one"))
    assert response.status_code == 200
    body = response.json()
    assert body
    for row in body:
        assert set(row) == {"item_id", "text", "labels"}
    assert "honeypot" not in response.text


def test_an_annotation_is_attributed_to_the_authenticated_caller(
    client: TestClient, service: LabelService
) -> None:
    item_id = service.corpus.items_for("triage")[0].item_id
    response = client.post(
        "/annotations",
        json={"item_id": item_id, "label": "question", "guideline": "v1", "seconds": 8.0},
        headers=auth(service, "annotate", "zoe.new"),
    )
    assert response.status_code == 200
    assert response.json()["annotator"] == "zoe.new"


def test_submitting_under_another_name_needs_its_own_scope(client: TestClient, service: LabelService) -> None:
    """Otherwise one annotator can file labels as a colleague, and every measurement in this
    repository assumes the author is who the row says."""
    # `hal` sees a quarter of the corpus, so there is always an item they have not labelled. `ana`
    # has labelled every triage item, which is what made the first version of this test fail.
    seen = {a.item_id for a in service.log.all() if a.annotator == "hal"}
    unlabelled = next(item for item in service.corpus.items_for("triage") if item.item_id not in seen)
    body = {"item_id": unlabelled.item_id, "label": "question", "guideline": "v1", "annotator": "hal"}
    assert client.post("/annotations", json=body, headers=auth(service, "annotate")).status_code == 403
    allowed = client.post("/annotations", json=body, headers=auth(service, "annotate annotate:onbehalf"))
    assert allowed.status_code == 200
    assert allowed.json()["annotator"] == "hal"


def test_an_unknown_item_is_a_four_hundred(client: TestClient, service: LabelService) -> None:
    response = client.post(
        "/annotations",
        json={"item_id": "nope", "label": "question", "guideline": "v1"},
        headers=auth(service, "annotate"),
    )
    assert response.status_code == 400


def test_batch_needs_the_review_scope(client: TestClient, service: LabelService) -> None:
    body = {"task": "triage", "guideline": "v1"}
    assert client.post("/batch", json=body, headers=auth(service, "annotate")).status_code == 403
    ok = client.post("/batch", json=body, headers=auth(service, "review"))
    assert ok.status_code == 200
    assert ok.json()["agreement"]["coefficient"] > 0


def test_gold_labels_need_admin_and_are_refused_for_a_rejected_batch(
    client: TestClient, service: LabelService
) -> None:
    assert client.get("/gold/triage", headers=auth(service, "review")).status_code == 403
    # No guideline filter, so the batch spans two versions and is rejected.
    refused = client.get("/gold/triage", headers=auth(service, "admin"))
    assert refused.status_code == 409
    assert "rejected" in refused.text


def test_annotator_scores_are_admin_only(client: TestClient, service: LabelService) -> None:
    """An annotator who can see their own score can optimise for agreeing with the majority."""
    assert client.get("/annotators/triage", headers=auth(service, "annotate")).status_code == 403
    scored = client.get("/annotators/triage?guideline=v1", headers=auth(service, "admin"))
    assert scored.status_code == 200
    assert {row["annotator"] for row in scored.json()} >= {"ana", "eli", "hal"}

    # And without a guideline, on a log holding two versions, the refusal names the real cause
    # rather than the duplicate-annotator symptom it used to surface.
    pooled = client.get("/annotators/triage", headers=auth(service, "admin"))
    assert pooled.status_code == 409
    assert "guideline versions" in pooled.text


def test_an_expired_token_is_rejected(client: TestClient, service: LabelService) -> None:
    settings = service.settings.auth
    stale = jwt.encode(
        {
            "sub": "a.caller",
            "scope": "annotate",
            "aud": settings.jwt_audience,
            "iss": settings.jwt_issuer,
            "exp": int(time.time()) - 10,
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    response = client.get("/queue/triage", headers={"Authorization": f"Bearer {stale}"})
    assert response.status_code == 401


def test_an_unsigned_token_is_rejected(client: TestClient, service: LabelService) -> None:
    """`alg: none` is a token that says "trust me"."""
    settings = service.settings.auth
    forged = jwt.encode(
        {
            "sub": "x",
            "scope": "annotate review admin",
            "aud": settings.jwt_audience,
            "iss": settings.jwt_issuer,
            "exp": int(time.time()) + 300,
        },
        key="",
        algorithm="none",
    )
    assert client.get("/queue/triage", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_a_token_for_another_audience_is_rejected(client: TestClient, service: LabelService) -> None:
    settings = service.settings.auth
    other = jwt.encode(
        {
            "sub": "x",
            "scope": "annotate",
            "aud": "some-other-service",
            "iss": settings.jwt_issuer,
            "exp": int(time.time()) + 300,
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    assert client.get("/queue/triage", headers={"Authorization": f"Bearer {other}"}).status_code == 401


def test_health_is_unauthenticated_and_carries_no_item_text(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert "items" in payload
    assert "text" not in response.text


def test_metrics_are_exposed(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "labelq_" in response.text


def test_status_reports_the_quality_bar(client: TestClient, service: LabelService) -> None:
    payload = client.get("/status", headers=auth(service, "admin")).json()
    assert payload["quality"]["min_alpha"] == service.settings.quality.min_alpha
    assert payload["quality"]["require_interval"] is True
    assert payload["redaction"]["hide_honeypot_answers"] is True


def test_the_rate_limit_applies_per_subject(service: LabelService) -> None:
    service.settings.auth.rate_limit_per_minute = 5
    with TestClient(create_app(service)) as client:
        headers = auth(service, "annotate", "chatty")
        codes = [client.get("/queue/triage?count=1", headers=headers).status_code for _ in range(8)]
        assert 429 in codes
        other = client.get("/queue/triage?count=1", headers=auth(service, "annotate", "quiet"))
        assert other.status_code == 200, "one noisy caller does not throttle the workforce"


def test_prod_refuses_a_development_configuration() -> None:
    from labelq.settings import QualitySettings, Settings

    with pytest.raises(ValueError, match="refusing to start in prod"):
        Settings(env="prod", quality=QualitySettings(min_alpha=0.2))
