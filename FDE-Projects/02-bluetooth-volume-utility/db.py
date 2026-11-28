"""
db.py -- SQLite / SQLAlchemy Persistence Layer for Bluetooth Device Profiles
=============================================================================

Persists device profiles and state updates across server restarts.
Automatically seeds the database from bluetooth_device_profiles.json if empty.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine

logger = logging.getLogger("btvol.db")

metadata = MetaData()

device_profiles_table = Table(
    "device_profiles",
    metadata,
    Column("mac_address", String(17), primary_key=True),
    Column("profile_id", String(32), index=True, nullable=False),
    Column("owner_user_id", String(64), index=True, nullable=False),
    Column("custom_device_name", String(128), nullable=False),
    Column("device_class", String(32), index=True, nullable=False),
    Column("frequency_tier", String(32), index=True, nullable=False),
    Column("connections_last_30d", Integer, default=0, nullable=False),
    Column("total_connections", Integer, default=0, nullable=False),
    Column("last_connected_at", DateTime(timezone=True), nullable=False),
    Column("last_disconnect_reason", String(48), default="UNSPECIFIED"),
    Column("profile_version", Integer, default=1, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("data_json", Text, nullable=False),
)


class DatabaseStorage:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(database_url, connect_args=connect_args)
        metadata.create_all(self.engine)
        logger.info("Initialized database persistence with URL: %s", database_url)

    def count(self) -> int:
        with self.engine.connect() as conn:
            stmt = select(device_profiles_table.c.mac_address)
            return len(conn.execute(stmt).fetchall())

    def seed_from_profiles(self, profiles_data: list[dict[str, Any]]) -> int:
        """Seeds records into the database if not already present."""
        inserted = 0
        with self.engine.begin() as conn:
            for p in profiles_data:
                mac = p["mac_address"]
                # Check if exists
                stmt = select(device_profiles_table.c.mac_address).where(device_profiles_table.c.mac_address == mac)
                if conn.execute(stmt).first():
                    continue

                hist = p.get("connection_history", {})
                last_conn = hist.get("last_connected_at")
                if isinstance(last_conn, str):
                    last_conn_dt = datetime.fromisoformat(last_conn.replace("Z", "+00:00"))
                elif isinstance(last_conn, datetime):
                    last_conn_dt = last_conn
                else:
                    last_conn_dt = datetime.now(timezone.utc)

                upd = p.get("updated_at")
                if isinstance(upd, str):
                    upd_dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
                elif isinstance(upd, datetime):
                    upd_dt = upd
                else:
                    upd_dt = datetime.now(timezone.utc)

                conn.execute(
                    device_profiles_table.insert().values(
                        mac_address=mac,
                        profile_id=p["profile_id"],
                        owner_user_id=p["owner_user_id"],
                        custom_device_name=p["custom_device_name"],
                        device_class=p["device_class"],
                        frequency_tier=hist.get("frequency_tier", "OCCASIONAL"),
                        connections_last_30d=hist.get("connections_last_30d", 0),
                        total_connections=hist.get("total_connections", 0),
                        last_connected_at=last_conn_dt,
                        last_disconnect_reason=hist.get("last_disconnect_reason", "UNSPECIFIED"),
                        profile_version=p.get("profile_version", 1),
                        updated_at=upd_dt,
                        data_json=json.dumps(p, default=str),
                    )
                )
                inserted += 1
        logger.info("Seeded %d profiles into database persistence", inserted)
        return inserted

    def load_all(self) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            stmt = select(device_profiles_table.c.data_json)
            rows = conn.execute(stmt).fetchall()
            return [json.loads(r[0]) for r in rows]

    def get_by_mac(self, mac: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            stmt = select(device_profiles_table.c.data_json).where(device_profiles_table.c.mac_address == mac)
            row = conn.execute(stmt).first()
            if row:
                return json.loads(row[0])
            return None

    def upsert_profile(self, profile_dict: dict[str, Any]) -> None:
        mac = profile_dict["mac_address"]
        hist = profile_dict.get("connection_history", {})
        last_conn = hist.get("last_connected_at")
        if isinstance(last_conn, str):
            last_conn_dt = datetime.fromisoformat(last_conn.replace("Z", "+00:00"))
        elif isinstance(last_conn, datetime):
            last_conn_dt = last_conn
        else:
            last_conn_dt = datetime.now(timezone.utc)

        upd = profile_dict.get("updated_at")
        if isinstance(upd, str):
            upd_dt = datetime.fromisoformat(upd.replace("Z", "+00:00"))
        elif isinstance(upd, datetime):
            upd_dt = upd
        else:
            upd_dt = datetime.now(timezone.utc)

        raw_json = json.dumps(profile_dict, default=str)

        with self.engine.begin() as conn:
            stmt = select(device_profiles_table.c.mac_address).where(device_profiles_table.c.mac_address == mac)
            exists = conn.execute(stmt).first()
            if exists:
                conn.execute(
                    device_profiles_table.update()
                    .where(device_profiles_table.c.mac_address == mac)
                    .values(
                        profile_id=profile_dict["profile_id"],
                        owner_user_id=profile_dict["owner_user_id"],
                        custom_device_name=profile_dict["custom_device_name"],
                        device_class=profile_dict["device_class"],
                        frequency_tier=hist.get("frequency_tier", "OCCASIONAL"),
                        connections_last_30d=hist.get("connections_last_30d", 0),
                        total_connections=hist.get("total_connections", 0),
                        last_connected_at=last_conn_dt,
                        last_disconnect_reason=hist.get("last_disconnect_reason", "UNSPECIFIED"),
                        profile_version=profile_dict.get("profile_version", 1),
                        updated_at=upd_dt,
                        data_json=raw_json,
                    )
                )
            else:
                conn.execute(
                    device_profiles_table.insert().values(
                        mac_address=mac,
                        profile_id=profile_dict["profile_id"],
                        owner_user_id=profile_dict["owner_user_id"],
                        custom_device_name=profile_dict["custom_device_name"],
                        device_class=profile_dict["device_class"],
                        frequency_tier=hist.get("frequency_tier", "OCCASIONAL"),
                        connections_last_30d=hist.get("connections_last_30d", 0),
                        total_connections=hist.get("total_connections", 0),
                        last_connected_at=last_conn_dt,
                        last_disconnect_reason=hist.get("last_disconnect_reason", "UNSPECIFIED"),
                        profile_version=profile_dict.get("profile_version", 1),
                        updated_at=upd_dt,
                        data_json=raw_json,
                    )
                )

    def delete_profile(self, mac: str) -> bool:
        with self.engine.begin() as conn:
            stmt = device_profiles_table.delete().where(device_profiles_table.c.mac_address == mac)
            res = conn.execute(stmt)
            return res.rowcount > 0
