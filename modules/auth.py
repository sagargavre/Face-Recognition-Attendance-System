"""
Administrator authentication service (login, logout, password change).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from database.db_connection import db_session
from modules.security import hash_password, verify_password


@dataclass
class AdminSession:
    admin_id: int
    username: str
    full_name: str
    logged_in_at: str


class AuthService:
    """Handles admin authentication backed by the SQLite Admins table."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = db_path
        self.current_session: Optional[AdminSession] = None

    def login(self, username: str, password: str) -> Tuple[bool, str, Optional[AdminSession]]:
        """Authenticate an admin user."""
        uname = (username or "").strip()
        pwd = password or ""
        if not uname or not pwd:
            return False, "Please enter both username and password.", None

        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT admin_id, username, password_hash, full_name FROM Admins WHERE username = ?",
                (uname,),
            ).fetchone()

            if not row or not verify_password(pwd, row["password_hash"]):
                return False, "Invalid username or password.", None

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "UPDATE Admins SET last_login = ? WHERE admin_id = ?",
                (now_str, row["admin_id"]),
            )

            session = AdminSession(
                admin_id=int(row["admin_id"]),
                username=str(row["username"]),
                full_name=str(row["full_name"]),
                logged_in_at=now_str,
            )
            self.current_session = session
            return True, "Login successful.", session

    def logout(self) -> None:
        """Clear the current administrator session."""
        self.current_session = None

    def is_authenticated(self) -> bool:
        return self.current_session is not None

    def change_password(
        self,
        username: str,
        current_password: str,
        new_password: str,
        confirm_password: str,
    ) -> Tuple[bool, str]:
        """Securely update an administrator password."""
        uname = (username or "").strip()
        if not current_password or not new_password:
            return False, "Current and new passwords are required."
        if len(new_password) < 6:
            return False, "New password must be at least 6 characters long."
        if new_password != confirm_password:
            return False, "New password and confirmation do not match."

        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT admin_id, password_hash FROM Admins WHERE username = ?",
                (uname,),
            ).fetchone()
            if not row or not verify_password(current_password, row["password_hash"]):
                return False, "Current password is incorrect."

            conn.execute(
                "UPDATE Admins SET password_hash = ? WHERE admin_id = ?",
                (hash_password(new_password), row["admin_id"]),
            )
        return True, "Password updated successfully."
