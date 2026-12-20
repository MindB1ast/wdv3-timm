"""Install a disposable OpenSSH identity in a fresh test directory."""

import os
import shutil
import subprocess
from pathlib import Path


def _private_acl(path):
    """Set and read back a protected, owner-only DACL on the empty fixture file."""
    import ctypes as c
    from ctypes.wintypes import DWORD, WORD

    api = c.WinDLL("advapi32")
    kernel = c.WinDLL("kernel32")
    # GetCurrentProcessToken() is the Windows 8+ pseudo-handle -4.
    # TOKEN_USER begins with the pointer to the user's SID.
    user = c.create_string_buffer(256)
    needed = DWORD()
    if not api.GetTokenInformation(c.c_void_p(-4), 1, user, len(user), c.byref(needed)):
        raise AssertionError("fixture-key: token unavailable")
    sid = c.c_void_p.from_buffer(user)
    acl = c.create_string_buffer(256)
    revision, full_control = 2, 0x1F01FF  # ACL_REVISION, FILE_ALL_ACCESS
    if not (api.InitializeAcl(acl, len(acl), revision)
            and api.AddAccessAllowedAce(acl, revision, full_control, sid)):
        raise AssertionError("fixture-key: ACL creation failed")
    file_object, owner_dacl, protected = 1, 0x05, 0x80000000
    if api.SetNamedSecurityInfoW(str(path), file_object, DWORD(owner_dacl | protected),
                                 sid, None, acl, None):
        raise AssertionError("fixture-key: ACL apply failed")
    owner, actual, descriptor = c.c_void_p(), c.c_void_p(), c.c_void_p()
    if api.GetNamedSecurityInfoW(str(path), file_object, owner_dacl, c.byref(owner), None,
                                 c.byref(actual), None, c.byref(descriptor)):
        raise AssertionError("fixture-key: ACL read failed")
    try:
        control, version = WORD(), DWORD()
        # Compare the single explicit allow ACE including flags, mask and SID.
        # The ACL's allocated capacity need not survive the round trip.
        ace, observed = c.c_void_p(), c.c_void_p()
        if not (api.GetSecurityDescriptorControl(descriptor, c.byref(control), c.byref(version))
                and control.value & 0x1000  # SE_DACL_PROTECTED
                and owner and api.EqualSid(owner, sid)
                and actual and api.IsValidAcl(actual)
                and WORD.from_address(actual.value + 4).value == 1  # ACL.AceCount
                and api.GetAce(acl, 0, c.byref(ace)) and api.GetAce(actual, 0, c.byref(observed))):
            raise AssertionError("fixture-key: ACL verification failed")
        length = WORD.from_address(ace.value + 2).value  # ACE_HEADER.AceSize
        if (WORD.from_address(observed.value + 2).value != length
                or c.string_at(observed, length) != c.string_at(ace, length)):
            raise AssertionError("fixture-key: ACL rule mismatch")
    finally:
        kernel.LocalFree(descriptor)


def _key_check(keygen, path, public):
    """Ask the local OpenSSH installation to read only our disposable file."""
    result = subprocess.run([keygen, "-y", "-P", "", "-f", path], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
    if result.returncode:
        diagnostic = result.stderr.lower()
        if b"bad permissions" in diagnostic or b"unprotected private key" in diagnostic:
            return "permissions-rejected"
        if b"invalid format" in diagnostic or b"error in libcrypto" in diagnostic:
            return "format-rejected"
        return "read-failed"
    return "verified" if result.stdout.split()[:2] == public.split()[:2] else "public-mismatch"


def _install_identity(path, identity):
    ssh = Path(shutil.which("ssh"))
    keygen = ssh.with_name("ssh-keygen.exe" if os.name == "nt" else "ssh-keygen")
    if not keygen.is_file():
        raise AssertionError("fixture-key: missing companion ssh-keygen")
    public = identity.export_public_key("openssh")
    raw = identity.export_private_key("openssh")
    if not (raw.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----\n")
            and raw.endswith(b"-----END OPENSSH PRIVATE KEY-----\n") and b"\r" not in raw):
        raise AssertionError("fixture-key: invalid OpenSSH framing")
    path.touch(mode=0o600, exist_ok=False)
    if os.name == "nt":
        # Probe the old chmod-only setup without exposing even a disposable
        # private key under inherited permissions. No SSH connection is made.
        path.chmod(0o600)
        before = _key_check(keygen, path, public)
        print(f"fixture-key: empty-before={before}", flush=True)
        _private_acl(path)
    elif path.stat().st_mode & 0o077:
        raise AssertionError("fixture-key: unsafe mode")
    path.write_bytes(raw)
    category = _key_check(keygen, path, public)
    if category != "verified":
        raise AssertionError(f"fixture-key: {category}")
