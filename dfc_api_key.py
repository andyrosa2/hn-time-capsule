"""Reads an API key stored under the Digital Forces API key rule.

Each key is a file %LOCALAPPDATA%\\dfc\\keys\\NAME.dpapi, encrypted with DPAPI for the
current Windows user and with the computer's salt file %LOCALAPPDATA%\\dfc\\keys\\salt
as the optional entropy. The rule and its rationale are in agent_instructions
(coding-standards.instructions.md, section "API Keys").
"""

import ctypes
import ctypes.wintypes
import os
from pathlib import Path

CRYPTPROTECT_UI_FORBIDDEN = 0x1


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _key_directory() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "dfc" / "keys"


def read_api_key(name: str) -> str:
    """Returns the API key saved as NAME, for example DFC_OPENROUTER_API_KEY."""
    key_directory = _key_directory()
    key_path = key_directory / f"{name}.dpapi"
    salt_path = key_directory / "salt"
    if not key_path.is_file():
        raise FileNotFoundError(f"API key file {key_path} does not exist; save the key {name} on this computer first.")
    encrypted = key_path.read_bytes()
    salt = salt_path.read_bytes()

    encrypted_buffer = ctypes.create_string_buffer(encrypted, len(encrypted))
    salt_buffer = ctypes.create_string_buffer(salt, len(salt))
    encrypted_blob = _DataBlob(len(encrypted), ctypes.cast(encrypted_buffer, ctypes.POINTER(ctypes.c_char)))
    salt_blob = _DataBlob(len(salt), ctypes.cast(salt_buffer, ctypes.POINTER(ctypes.c_char)))
    plain_blob = _DataBlob()

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    succeeded = crypt32.CryptUnprotectData(
        ctypes.byref(encrypted_blob), None, ctypes.byref(salt_blob), None, None,
        CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(plain_blob))
    if not succeeded:
        error = ctypes.WinError(ctypes.get_last_error())
        raise OSError(f"DPAPI could not decrypt {key_path}: {error}")
    try:
        return ctypes.string_at(plain_blob.pbData, plain_blob.cbData).decode("utf-8")
    finally:
        kernel32.LocalFree(plain_blob.pbData)
