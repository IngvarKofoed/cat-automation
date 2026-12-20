# linux-compute.sh connects to the Pi at 192.168.1.122 by default

With no argument, `linux-compute.sh` now streams from the Pi at `http://192.168.1.122:8000`
instead of `localhost:8000`. The edge never runs on the compute PC, so the old default
collected nothing. A first argument or `CAT_PI_URL` still overrides it.

## Detail
- Found when the first real launch (19 Dec) received no frames for a day. It had defaulted to
  localhost, and the process was up the whole time, with no error showing in the UI.
- `catpi.local` was rejected as the default because it does not resolve from this Ubuntu
  install, even though avahi and nss-mdns are present. The Pi's mDNS name was not established.
- Limit: the IP was taken from the ARP table, not from a DHCP reservation. If the router
  reassigns it, the launcher silently points at nothing again. A reservation (or working mDNS)
  is what makes it stable.
- Revisits `2026-12-19-linux-compute-launcher`. `compute.sh` and `compute.ps1` keep localhost.
