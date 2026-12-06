# Computer Networking Reference Notes

## DNS Iterative vs Recursive Resolution
The Domain Name System resolves human-readable hostnames to IP addresses across a hierarchy of root, Top-Level Domain (TLD), and authoritative nameservers. In recursive resolution, a stub resolver delegates full traversal to a recursive resolver, whereas iterative queries return referrals step-by-step. Cached resource records expire according to their Time-To-Live (TTL) value, over UDP port 53 or encrypted DoH.

## HTTP/2 Stream Multiplexing and HPACK
HTTP/2 runs over a single underlying connection and splits messages into binary frames tagged with unique stream identifiers, enabling concurrent multiplexed requests without HTTP head-of-line blocking across streams. It also uses HPACK static and dynamic header tables with Huffman encoding to compress repetitive metadata fields.

## TLS 1.3 Key Exchange and Forward Secrecy
TLS 1.3 eliminates legacy RSA static key transport and requires ephemeral Diffie-Hellman key exchange (ECDHE) with AEAD ciphersuites (such as AES-GCM or ChaCha20-Poly1305) to guarantee forward secrecy. Sending the client `key_share` directly inside `ClientHello` reduces setup to one round-trip (`1-RTT`), while optional `0-RTT` early data trades forward anti-replay safety for latency.

## QUIC Connection Migration over UDP
QUIC embeds transport-level encryption and independent multiplexed streams directly on top of UDP packets instead of TCP, eliminating transport-layer cross-stream head-of-line blocking when one packet drops. By identifying endpoints with variable-length Connection IDs rather than the 4-tuple `(src_ip, src_port, dst_ip, dst_port)`, clients migrating seamlessly between Wi-Fi and cellular networks keep sessions alive without re-negotiation.
