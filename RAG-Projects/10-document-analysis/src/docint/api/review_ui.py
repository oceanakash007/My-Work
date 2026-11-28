"""The review UI: server-rendered HTML, no build step, no JavaScript framework.

What a reviewer needs, in one screen:

1. The flagged value and **why** it was flagged, in words.
2. The quoted source sentence.
3. The **page image with the exact location boxed** — which is the whole reason
   the pipeline carries coordinates from the first parse to here.
4. Approve, or correct with a new value, with their name on it.

Server-rendered on purpose. A review tool is used by a compliance officer or a
contract manager on a corporate laptop, and the cheapest way to make it never
work is to require a front-end build. Plain HTML with a form POST has no version
skew, needs no bundler, works with the browser's back button, and is auditable by
reading it.

The page is also deliberately plain to look at. This is a tool for checking
whether a number is right, not a dashboard, and every visual element that is not
the value, the reason, or the highlighted source is something between the
reviewer and the decision.
"""

from __future__ import annotations

import html
import json
from typing import Any

STYLE = """
:root {
  --ink: #18181b; --muted: #52525b; --line: #e4e4e7; --bg: #fafafa; --card: #ffffff;
  --flag: #b91c1c; --flag-bg: #fef2f2; --ok: #15803d; --accent: #1d4ed8;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
header { background: var(--card); border-bottom: 1px solid var(--line); padding: 14px 22px; }
header h1 { margin: 0; font-size: 17px; font-weight: 650; }
header p { margin: 3px 0 0; color: var(--muted); font-size: 13px; }
main { max-width: 1120px; margin: 0 auto; padding: 22px; }
.card {
  background: var(--card); border: 1px solid var(--line); border-radius: 8px;
  padding: 18px 20px; margin-bottom: 18px;
}
.card h2 { margin: 0 0 4px; font-size: 15px; font-weight: 650; }
.meta { color: var(--muted); font-size: 13px; margin: 0 0 12px; }
.value { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 15px; font-weight: 600; }
.reasons { background: var(--flag-bg); border-left: 3px solid var(--flag); padding: 10px 12px; border-radius: 4px; }
.reasons ul { margin: 6px 0 0; padding-left: 18px; }
.reasons li { font-size: 13.5px; }
blockquote {
  margin: 12px 0; padding: 10px 14px; border-left: 3px solid var(--line);
  color: var(--ink); background: #f8fafc; font-size: 14px;
}
img.page { width: 100%; border: 1px solid var(--line); border-radius: 6px; display: block; }
form { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; margin-top: 14px; }
label { display: block; font-size: 12.5px; color: var(--muted); margin-bottom: 3px; }
input[type=text] {
  padding: 7px 9px; border: 1px solid var(--line); border-radius: 5px;
  font-size: 14px; min-width: 190px;
}
button {
  padding: 8px 15px; border-radius: 5px; border: 1px solid transparent; font-size: 14px;
  font-weight: 560; cursor: pointer;
}
button.approve { background: var(--ok); color: #fff; }
button.correct { background: var(--accent); color: #fff; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--line); }
th { color: var(--muted); font-weight: 560; }
a { color: var(--accent); }
.empty { color: var(--muted); padding: 26px 0; text-align: center; }
.tag {
  display: inline-block; font-size: 11.5px; padding: 1px 7px; border-radius: 99px;
  background: var(--flag-bg); color: var(--flag); font-weight: 560;
}
.grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr); gap: 20px; }
@media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
"""


def _escape(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_escape(title)}</title><style>{STYLE}</style></head><body>"
        f"{body}</body></html>"
    )


def queue_page(items: list[dict[str, Any]], counts: dict[str, int]) -> str:
    rows = []
    for item in items:
        value = item.get("value_text") or item.get("value_json") or "—"
        reasons = json.loads(str(item.get("reasons") or "[]"))
        rows.append(
            "<tr>"
            f"<td><a href='/review/{_escape(item['doc_id'])}/{_escape(item['name'])}'>"
            f"{_escape(item['doc_id'])}</a></td>"
            f"<td>{_escape(item['name'])}</td>"
            f"<td class='value'>{_escape(str(value)[:48])}</td>"
            f"<td>{float(item['confidence']):.2f}</td>"
            f"<td>{_escape(reasons[0] if reasons else '')}</td>"
            "</tr>"
        )
    table = (
        "<table><thead><tr><th>document</th><th>field</th><th>extracted value</th>"
        "<th>confidence</th><th>why it is here</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        if rows
        else "<p class='empty'>Nothing is awaiting review.</p>"
    )
    body = (
        "<header><h1>Review queue</h1>"
        f"<p>{len(items)} field(s) awaiting a human · {counts.get('extractions', 0)} extraction(s) "
        f"over {counts.get('documents', 0)} document(s)</p></header>"
        f"<main><div class='card'><h2>Flagged fields</h2>"
        "<p class='meta'>Lowest confidence first. A field is here because its confidence fell below the "
        "threshold, or because it failed a cross-field check — the reason is in the last column.</p>"
        f"{table}</div></main>"
    )
    return page("Review queue — docint", body)


def review_page(
    item: dict[str, Any],
    issues: list[dict[str, Any]],
    image_url: str,
    reviewer: str = "",
) -> str:
    """One field, with its reasons, its quote, and the highlighted page."""
    value = item.get("value_text") or item.get("value_json") or "—"
    reasons = json.loads(str(item.get("reasons") or "[]"))
    reason_items = "".join(f"<li>{_escape(reason)}</li>" for reason in reasons) or "<li>no reason recorded</li>"
    issue_rows = "".join(
        f"<tr><td><span class='tag'>{_escape(issue['severity'])}</span> {_escape(issue['rule'])}</td>"
        f"<td>{_escape(issue['detail'] or issue['message'])}</td></tr>"
        for issue in issues
    )
    issues_block = (
        f"<div class='card'><h2>Cross-field checks that failed</h2><table><tbody>{issue_rows}</tbody></table></div>"
        if issue_rows
        else ""
    )

    left = (
        "<div class='card'>"
        f"<h2>{_escape(item['name'])}</h2>"
        f"<p class='meta'>{_escape(item['doc_id'])} · page {_escape(item.get('page'))} · "
        f"{_escape(item.get('clause_label') or 'no clause label')} · extracted by "
        f"{_escape(item.get('method'))}</p>"
        f"<p class='value'>{_escape(value)}</p>"
        f"<div class='reasons'><strong>Flagged because</strong><ul>{reason_items}</ul></div>"
        f"<blockquote>{_escape(item.get('quote') or 'no source text recorded')}</blockquote>"
        "<form method='post' action='/review/decide'>"
        f"<input type='hidden' name='doc_id' value='{_escape(item['doc_id'])}'>"
        f"<input type='hidden' name='field_name' value='{_escape(item['name'])}'>"
        f"<div><label for='reviewer'>your name</label>"
        f"<input type='text' id='reviewer' name='reviewer' value='{_escape(reviewer)}' required "
        "placeholder='a.reviewer'></div>"
        "<div><label for='new_value'>corrected value (leave blank to approve)</label>"
        "<input type='text' id='new_value' name='new_value' placeholder='e.g. 2027-01-12'></div>"
        "<div><label for='note'>note</label><input type='text' id='note' name='note' "
        "placeholder='why, in a few words'></div>"
        "<button class='approve' name='decision' value='approved' type='submit'>Approve as extracted</button>"
        "<button class='correct' name='decision' value='corrected' type='submit'>Save correction</button>"
        "</form></div>"
    )
    page_label = _escape(item.get("page"))
    right = (
        "<div class='card'><h2>Source</h2>"
        "<p class='meta'>The box is the exact rectangle this value was read from.</p>"
        f"<img class='page' src='{_escape(image_url)}' alt='page {page_label} with the extracted "
        "value highlighted'></div>"
    )
    body = (
        "<header><h1>Review a flagged field</h1>"
        "<p><a href='/review'>&larr; back to the queue</a></p></header>"
        f"<main>{issues_block}<div class='grid'>{left}{right}</div></main>"
    )
    return page(f"{item['doc_id']} · {item['name']} — docint", body)


def decided_page(doc_id: str, field_name: str, decision: str, reviewer: str) -> str:
    body = (
        "<header><h1>Recorded</h1></header>"
        "<main><div class='card'>"
        f"<h2>{_escape(field_name)} on {_escape(doc_id)}</h2>"
        f"<p>{_escape(decision)} by {_escape(reviewer)}. The decision, the old value, the new value and the "
        "timestamp are in the audit log.</p>"
        "<p><a href='/review'>Back to the queue</a></p>"
        "</div></main>"
    )
    return page("Recorded — docint", body)


def error_page(message: str) -> str:
    body = (
        "<header><h1>That did not work</h1></header>"
        f"<main><div class='card'><p>{_escape(message)}</p>"
        "<p><a href='/review'>Back to the queue</a></p></div></main>"
    )
    return page("Error — docint", body)
