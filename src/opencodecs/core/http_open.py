"""``urllib.request.urlopen`` for the readers that open a caller's URL.

It differs from urllib's own in what a server can bring about:

* The caller's headers, credentials usually, go only to the server they were
  given for. urllib repeats them to whichever one a redirect names.
* A redirect to a loopback or link-local address, or to a cloud's metadata
  service at another one, is followed only from a server on such an address:
  a remote one must not choose what a program reads from its own machine or
  from that service.
* Only ``http`` and ``https`` URLs open, not ``file`` or ``ftp`` ones.
"""

from __future__ import annotations

import functools
import ipaddress
import urllib.parse
import urllib.request

#: Headers that say what is asked for, not who asks.
_REQUEST_HEADERS = frozenset(("range", "accept", "accept-encoding", "user-agent"))


#: Where clouds serve a machine's credentials, besides link-local addresses:
#: Alibaba, Azure, AWS over IPv6, and Google over IPv6.
_METADATA = frozenset(map(ipaddress.ip_address, (
    "100.100.100.200", "168.63.129.16", "fd00:ec2::254", "fd20:ce::254")))


class RedirectError(ValueError):
    """A server redirected to an address that is not followed."""


def _origin(url: str) -> tuple[str, str]:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"not an http(s) URL: {url!r}")
    return parts.scheme, parts.netloc.lower()


def _local_scope(sock) -> str | None:
    """"loopback", "link-local", or "metadata" if ``sock``'s other end is
    that, or None."""
    address = ipaddress.ip_address(sock.getpeername()[0].partition("%")[0])
    address = getattr(address, "ipv4_mapped", None) or address
    return ("loopback" if address.is_loopback else
            "link-local" if address.is_link_local else
            "metadata" if address in _METADATA else None)


def _check_address(request, sock) -> None:
    """Refuse a redirect that leads from another kind of address to a local one.

    The server that sent the redirect is what counts, not the one the caller
    asked, which may have handed over to a remote one. The address is the
    connection's own, so a name that resolves to a local address is caught
    as well. A proxy's address says nothing.
    """
    if request.has_proxy() or getattr(request, "_tunnel_host", None):
        return
    request.scope = scope = _local_scope(sock)
    sender = getattr(request, "sender", None)
    if sender is not None and scope and getattr(sender, "scope", None) != scope:
        raise RedirectError(
            f"{sender.host} redirects to {request.host}, a {scope} address, "
            f"which is not followed")


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.sender = req
            if _origin(newurl) != _origin(req.full_url):
                new.headers = {name: value for name, value in new.headers.items()
                               if name.lower() in _REQUEST_HEADERS}
        return new


class _Checked:
    """A urllib handler whose connections check where they lead before they send."""

    def do_open(self, http_class, req, **options):
        class Connection(http_class):
            def connect(self):
                super().connect()
                try:
                    _check_address(req, self.sock)
                except BaseException:
                    self.close()
                    raise

        return super().do_open(Connection, req, **options)


class _HTTP(_Checked, urllib.request.HTTPHandler):
    pass


class _HTTPS(_Checked, urllib.request.HTTPSHandler):
    pass


@functools.lru_cache(maxsize=1)
def _opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    for handler in (urllib.request.ProxyHandler, urllib.request.UnknownHandler,
                    _HTTP, _HTTPS, _Redirects, urllib.request.HTTPDefaultErrorHandler,
                    urllib.request.HTTPErrorProcessor):
        opener.add_handler(handler())
    return opener


def open_url(url: str, *, headers=None, timeout: float | None = None,
             method: str | None = None, opener=None):
    """The response to a request for ``url``, as ``urlopen`` returns it.

    ``opener`` is a caller's own ``OpenerDirector``, which then decides about
    redirects and headers itself.
    """
    _origin(url)
    request = urllib.request.Request(url, headers=dict(headers or {}), method=method)
    options = {} if timeout is None else {"timeout": timeout}
    return (opener or _opener()).open(request, **options)


__all__ = ["RedirectError", "open_url"]
