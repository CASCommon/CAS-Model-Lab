"""Outgoing HTTP, and the rule for what counts as leaving the local network."""

from __future__ import annotations

import ipaddress
import socket
import ssl
import sys
from functools import lru_cache
from urllib.parse import urlsplit

import httpx

from . import __version__

USER_AGENT = f"cas-model-lab/{__version__}"

# This computer, private networks and link-local addresses. 100.64.0.0/10 is what Tailscale uses, so a
# tailnet counts as the user's own network.
_OWN_NETWORKS = [
    ipaddress.ip_network(n)
    for n in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "100.64.0.0/10",
        "::1/128",
        "fc00::/7",
        "fe80::/10",
    )
]


@lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    """Trust the operating system's certificates, as the user's browser does.

    That keeps downloads working behind company proxies and antivirus software that inspects TLS.
    """
    context = ssl.create_default_context()
    if sys.platform == "darwin" and not context.get_ca_certs():
        import certifi

        context.load_verify_locations(certifi.where())
    return context


def client(**kwargs) -> httpx.Client:
    """For downloads, from a worker thread."""
    return httpx.Client(
        **_defaults(kwargs, httpx.Timeout(30, connect=15)), verify=ssl_context(), follow_redirects=True
    )


def local_client(**kwargs) -> httpx.AsyncClient:
    """For engines on this computer. Never goes through a proxy."""
    return httpx.AsyncClient(**_defaults(kwargs, httpx.Timeout(None, connect=5)), trust_env=False)


def endpoint_client(external: bool, **kwargs) -> httpx.AsyncClient:
    if not external:
        return local_client(**kwargs)
    return httpx.AsyncClient(**_defaults(kwargs, httpx.Timeout(None, connect=15)), verify=ssl_context())


def _defaults(kwargs: dict, timeout: httpx.Timeout) -> dict:
    return {
        "timeout": timeout,
        **kwargs,
        "headers": {"User-Agent": USER_AGENT, **kwargs.get("headers", {})},
    }


def is_external(url: str) -> bool:
    """True unless every address behind the URL is this computer or the local network.

    Model Lab asks for consent before sending prompts to an external address, so anything that cannot be
    resolved counts as external.
    """
    host = urlsplit(url).hostname
    if not host:
        return True
    try:
        found = {ipaddress.ip_address(host)}
    except ValueError:
        try:
            found = {
                ipaddress.ip_address(info[4][0].split("%")[0])
                for info in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            }
        except OSError:
            return True
    return not all(any(a in network for network in _OWN_NETWORKS) for a in map(_plain, found))


def _plain(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """See through IPv4 addresses that are written as IPv6."""
    return getattr(address, "ipv4_mapped", None) or address
