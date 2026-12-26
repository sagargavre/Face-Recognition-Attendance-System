"""
Security helpers: salted PBKDF2 password hashing and strict input validation.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Tuple

_HASH_ITERATIONS = 120_000
_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_STUDENT_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{1,31}$")
_ROLL_NUMBER_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-/]{0,31}$")
_NAME_REGEX = re.compile(r"^[A-Za-z][A-Za-z\s.'\-]{1,79}$")


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    if not plain_password or len(plain_password) < 4:
        raise ValueError("Password must be at least 4 characters long.")
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        plain_password.encode("utf-8"),
        salt.encode("utf-8"),
        _HASH_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_HASH_ITERATIONS}${salt}${digest}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    if not plain_password or not stored_hash:
        return False
    try:
        algorithm, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        actual_hex = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        ).hex()
        return hmac.compare_digest(actual_hex, expected_hex)
    except (ValueError, TypeError):
        return False


def validate_student_fields(
    student_id: str,
    name: str,
    roll_number: str,
    department: str,
    class_name: str,
    email: str,
) -> Tuple[bool, str]:
    """Validate all student registration / update fields."""
    sid = (student_id or "").strip()
    full_name = (name or "").strip()
    roll = (roll_number or "").strip()
    dept = (department or "").strip()
    cls = (class_name or "").strip()
    mail = (email or "").strip()

    if not sid:
        return False, "Student ID is required."
    if not _STUDENT_ID_REGEX.match(sid):
        return False, "Student ID must be 2–32 characters (letters, numbers, '-' or '_')."

    if not full_name:
        return False, "Full Name is required."
    if not _NAME_REGEX.match(full_name):
        return False, "Full Name must contain only letters, spaces, dots, hyphens, or apostrophes."

    if not roll:
        return False, "Roll Number is required."
    if not _ROLL_NUMBER_REGEX.match(roll):
        return False, "Roll Number must be 1–32 alphanumeric characters (may include '-', '_', '/')."

    if not dept:
        return False, "Department is required."

    if not cls:
        return False, "Class/Year is required."

    if not mail:
        return False, "Email Address is required."
    if not _EMAIL_REGEX.match(mail):
        return False, "Please enter a valid email address (e.g., student@college.edu)."

    return True, ""


def sanitize_filename(value: str) -> str:
    """Create a filesystem-safe token from an arbitrary identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", (value or "").strip())
    return cleaned.strip("_") or "item"
