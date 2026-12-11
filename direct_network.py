"""Use the configured Windows interface for this refresh process and its workers."""

import ipaddress
import os
import socket
import struct
import subprocess


IP_UNICAST_IF = 31


def use_direct_interface(alias):
    import ctypes

    import dns.query
    import dns.resolver

    luid = ctypes.c_uint64()
    index = ctypes.c_uint32()
    api = ctypes.windll.iphlpapi
    status = api.ConvertInterfaceAliasToLuid(ctypes.c_wchar_p(alias), ctypes.byref(luid))
    if not status:
        status = api.ConvertInterfaceLuidToIndex(ctypes.byref(luid), ctypes.byref(index))
    if status:
        raise ctypes.WinError(status)

    command = ("(Get-DnsClientServerAddress -InterfaceAlias $env:QUANT_DIRECT_INTERFACE "
               "-AddressFamily IPv4 -ErrorAction Stop).ServerAddresses")
    servers = os.environ.get('QUANT_DIRECT_DNS')
    if servers is None:
        servers = ' '.join(subprocess.check_output(
            ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
            env={**os.environ, 'QUANT_DIRECT_INTERFACE': alias},
            creationflags=subprocess.CREATE_NO_WINDOW, text=True, timeout=15,
        ).split())
        if not servers:
            raise RuntimeError(f'No IPv4 DNS server configured on {alias}')
        os.environ['QUANT_DIRECT_DNS'] = servers

    resolver = dns.resolver.Resolver(configure=False)
    resolver.nameservers = servers.split()
    resolver.cache = dns.resolver.Cache()
    base_socket = socket.socket
    getaddrinfo = socket.getaddrinfo

    def bind_interface(sock):
        if sock.family == socket.AF_INET:
            sock.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, struct.pack('!I', index.value))
        elif sock.family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, IP_UNICAST_IF, struct.pack('=I', index.value))

    def dns_socket(*args):
        sock = base_socket(*args)
        try:
            bind_interface(sock)
        except OSError:
            sock.close()
            raise
        return sock

    def direct_addresses(host, port, family=0, kind=0, proto=0, flags=0):
        try:
            return getaddrinfo(host, port, family, kind, proto, flags | socket.AI_NUMERICHOST)
        except socket.gaierror:
            if (flags & socket.AI_NUMERICHOST or not host or
                    (isinstance(host, str) and host.rstrip('.').lower() == 'localhost')):
                return getaddrinfo(host, port, family, kind, proto, flags)
        try:
            answer = resolver.resolve_name(host, family=family)
        except dns.exception.DNSException as error:
            raise socket.gaierror(socket.EAI_AGAIN, f'{alias} DNS lookup failed for {host}') from error
        return [row for address in answer.addresses()
                for row in getaddrinfo(address, port, family, kind, proto, flags | socket.AI_NUMERICHOST)]

    class DirectSocket(base_socket):
        def _destination(self, address):
            if self.family not in (socket.AF_INET, socket.AF_INET6):
                return address
            host, port, *_ = address
            try:
                ip = ipaddress.ip_address(host)
            except ValueError:
                resolved = direct_addresses(host, port, self.family, self.type, self.proto)
                address = resolved[0][4]
                ip = ipaddress.ip_address(address[0])
            if not ip.is_loopback:
                bind_interface(self)
            return address

        def connect(self, address):
            return super().connect(self._destination(address))

        def connect_ex(self, address):
            return super().connect_ex(self._destination(address))

    os.environ['no_proxy'] = '*'
    dns.query.socket_factory = dns_socket
    socket.getaddrinfo = direct_addresses
    socket.socket = DirectSocket
