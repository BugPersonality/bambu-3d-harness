"""Python 3.12 implicit-TLS FTPS (``:990``) client and P2S eMMC directory probe."""

from __future__ import annotations

import contextlib
import ftplib
import socket
import ssl
from collections.abc import Callable, Sequence
from typing import Any, Final

from harness.config import P2S_FTPS_PORT, get_ftps_upload_dir_override

_EMMC_PROBE_CANDIDATES: Final[tuple[str, ...]] = ("/cache", "/model", "/")


def _create_bambu_tls_context() -> ssl.SSLContext:
    """Create a TLS client context for Bambu LAN self-signed certs on trusted local LAN."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


class ImplicitFTP_TLS(ftplib.FTP_TLS):
    """Python 3.12 implicit-TLS FTPS (``:990``) client with data-channel TLS session reuse.

    Two critical Python 3.12 ``ftplib.FTP_TLS`` fixes for Bambu Lab printers:
    1. Wraps the control socket in TLS inside ``connect()`` *before* reading the
       initial 220 welcome banner (implicit TLS; prevents sending illegal ``AUTH TLS``).
    2. Overrides ``ntransfercmd()`` to call ``ftplib.FTP.ntransfercmd`` directly
       (avoiding ``FTP_TLS`` double-wrapping!) and wraps the data socket ONCE with
       ``session=getattr(self.sock, "session", None)``.
    """

    _prot_p: bool

    def __init__(
        self,
        host: str = "",
        user: str = "",
        passwd: str = "",
        acct: str = "",
        *,
        context: ssl.SSLContext | None = None,
        timeout: float = 15.0,
    ) -> None:
        tls_ctx = context if context is not None else _create_bambu_tls_context()
        super().__init__(
            host=host,
            user=user,
            passwd=passwd,
            acct=acct,
            context=tls_ctx,
            timeout=timeout,
        )

    def connect(
        self,
        host: str = "",
        port: int = 0,
        timeout: float = -999,
        source_address: tuple[str, int] | None = None,
    ) -> str:
        if host != "":
            self.host = host
        if port > 0:
            self.port = port
        elif self.port == ftplib.FTP_PORT:
            self.port = P2S_FTPS_PORT
        if timeout != -999:
            self.timeout = timeout
        if source_address is not None:
            self.source_address = source_address

        raw_sock = socket.create_connection(
            (self.host, self.port),
            self.timeout,
            source_address=self.source_address,
        )
        try:
            self.af = raw_sock.family
            self.sock = self.context.wrap_socket(raw_sock, server_hostname=self.host)
            self.file = self.sock.makefile("r", encoding=self.encoding)
            self.welcome = self.getresp()
        except Exception:
            if getattr(self, "sock", None) is not None:
                with contextlib.suppress(OSError, AttributeError):
                    self.close()
            else:
                with contextlib.suppress(OSError, AttributeError):
                    raw_sock.close()
            raise
        return self.welcome

    def ntransfercmd(
        self,
        cmd: str,
        rest: int | str | None = None,
    ) -> tuple[socket.socket, int | None]:
        # Call base FTP.ntransfercmd (NOT super().ntransfercmd!) to avoid double-wrapping TLS
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        if getattr(self, "_prot_p", False):
            session = getattr(self.sock, "session", None)
            try:
                conn = self.context.wrap_socket(
                    conn,
                    server_hostname=self.host,
                    session=session,
                )
            except Exception:
                with contextlib.suppress(OSError, AttributeError):
                    conn.close()
                raise
        return conn, size

    def storbinary(
        self,
        cmd: str,
        fp: Any,
        blocksize: int = 8192,
        callback: Callable[[bytes], object] | None = None,
        rest: int | str | None = None,
    ) -> str:
        self.voidcmd("TYPE I")
        with self.transfercmd(cmd, rest) as conn:
            while buf := fp.read(blocksize):
                conn.sendall(buf)
                if callback is not None:
                    callback(buf)
        return self.voidresp()

    def retrlines(
        self,
        cmd: str,
        callback: Callable[[str], object] | None = None,
    ) -> str:
        cb: Callable[[str], object] = callback if callback is not None else print
        self.sendcmd("TYPE A")
        with self.transfercmd(cmd) as conn, conn.makefile("r", encoding=self.encoding) as fp:
            while True:
                line = fp.readline(self.maxline + 1)
                if len(line) > self.maxline:
                    raise ftplib.Error(f"got more than {self.maxline} bytes")
                if not line:
                    break
                if line.endswith("\r\n"):
                    line = line[:-2]
                elif line.endswith("\n"):
                    line = line[:-1]
                cb(line)
        return self.voidresp()

    def retrbinary(
        self,
        cmd: str,
        callback: Callable[[bytes], object],
        blocksize: int = 8192,
        rest: int | str | None = None,
    ) -> str:
        self.voidcmd("TYPE I")
        with self.transfercmd(cmd, rest) as conn:
            while data := conn.recv(blocksize):
                callback(data)
        return self.voidresp()


def probe_emmc_upload_dir(
    ftp: ftplib.FTP,
    candidates: Sequence[str] = _EMMC_PROBE_CANDIDATES,
    *,
    override_dir: str | None = None,
) -> tuple[str, str]:
    """Safely probe P2S internal eMMC directories (``/cache``, ``/model``, ``/``).

    Honors explicit ``override_dir`` or ``HARNESS_FTPS_UPLOAD_DIR`` when set.
    Returns ``(remote_dir, project_file_uri_prefix)``.
    """
    configured = override_dir if override_dir is not None else get_ftps_upload_dir_override()
    if configured is not None and configured.strip():
        raw_override = configured.strip()
        if any(ch in raw_override for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"Invalid FTPS upload dir override: {configured!r}")
        stripped_ov = raw_override.strip("/")
        norm_ov = "/" if not stripped_ov else f"/{stripped_ov}"
        ftp.cwd(norm_ov)
        uri_prefix = "ftp:///" if norm_ov == "/" else f"ftp://{norm_ov}/"
        return norm_ov, uri_prefix

    for remote_dir in candidates:
        stripped = remote_dir.strip("/")
        norm_dir = "/" if not stripped else f"/{stripped}"
        try:
            ftp.cwd(norm_dir)
            # Confirm directory listing succeeds without 550 / transient errors
            ftp.nlst()
            uri_prefix = "ftp:///" if norm_dir == "/" else f"ftp://{norm_dir}/"
            return norm_dir, uri_prefix
        except (ftplib.error_perm, ftplib.error_temp, OSError):
            continue
    return "/", "ftp:///"


__all__ = [
    "ImplicitFTP_TLS",
    "_create_bambu_tls_context",
    "probe_emmc_upload_dir",
]
