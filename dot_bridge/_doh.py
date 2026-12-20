"""Strict DNS wire questions and answers for the optional callback resolver."""

import re
from collections.abc import Callable

import dns.flags
import dns.message
import dns.name
import dns.rcode
from dns.rdataclass import IN
from dns.rdatatype import A, AAAA, CNAME, SOA


_LABEL = re.compile(rb"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


def _check_name(name: dns.name.Name) -> None:
    if (not name.is_absolute() or len(name.labels) < 3
            or not all(_LABEL.fullmatch(label) for label in name.labels[:-1])):
        raise ValueError


def _answer(query: dns.message.Message, wire: bytes) -> tuple[list[dns.name.Name], list[str]]:
    # Preserve individual RRs: merging singleton CNAME sets could hide a conflict.
    reply = dns.message.from_wire(wire, one_rr_per_rrset=True)
    question = query.question[0]
    if (not query.is_response(reply) or reply.question != query.question
            or reply.flags & dns.flags.TC or reply.rcode() != dns.rcode.NOERROR
            or reply.additional or reply.had_tsig
            or any(rr.rdclass != IN or rr.rdtype != SOA for rr in reply.authority)):
        raise ValueError

    links = {}
    records = []
    for rr in reply.answer:
        if rr.rdclass != IN or len(rr) != 1:
            raise ValueError
        if rr.rdtype == CNAME:
            if rr.name in links or len(links) >= 8:
                raise ValueError
            _check_name(rr[0].target)
            links[rr.name] = rr[0].target
        elif rr.rdtype == question.rdtype:
            records.append(rr)
        else:
            raise ValueError

    chain = [question.name]
    while chain[-1] in links:
        target = links.pop(chain[-1])
        if target in chain:
            raise ValueError
        chain.append(target)
    if links or any(rr.name != chain[-1] for rr in records):
        raise ValueError
    # Require a matching negative SOA rather than accepting an incomplete reply.
    if not records and (len(reply.authority) != 1
                        or not chain[-1].is_subdomain(reply.authority[0].name)):
        raise ValueError
    return chain, [rr[0].address for rr in records]


def resolve(host: str, exchange: Callable[[bytes], bytes]) -> list[str]:
    # Construct labels literally, without DNS text escapes or search domains.
    name = dns.name.Name(host.removesuffix(".").encode("ascii").split(b".") + [b""])
    _check_name(name)
    addresses = []
    previous = None
    for family in (A, AAAA):
        query = dns.message.make_query(name, family)
        chain, values = _answer(query, exchange(query.to_wire()))
        if previous is not None and previous != chain:
            raise ValueError
        previous = chain
        addresses.extend(values)
    return addresses
