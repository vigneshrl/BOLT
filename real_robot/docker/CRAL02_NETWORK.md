# cral02: adding the robot network without touching the campus connection

cral02 has one wired port, `eno1`. It's the campus link (128.143.71.154, default route via 128.143.71.1, DHCP).
**Never change `eno1`.** The robot gets its own USB-C Ethernet adapter, with a static address on the robot subnet
and **no gateway**. Only 192.168.123.x traffic goes to the robot; everything else stays on `eno1`.

Both NetworkManager and systemd-networkd are active on cral02. `/etc/netplan/99_config.yaml` is root-only, so
check step 0 with whoever administers the machine.

0. **(sudo, read-only)** `sudo cat /etc/netplan/99_config.yaml`. It should only name `eno1` (or say
   `renderer: NetworkManager`). If it has a wildcard match such as `en*` with `dhcp4: true`, stop and ask the admin:
   a new port could then be auto-configured.
1. Note the current state: `ip route show default` (expect one line, `via 128.143.71.1 dev eno1`).
2. Plug in the USB-C adapter **without** the cable to the robot. `ip -br link` shows a new `enx...` interface.
3. `ip route show default`: still only the `eno1` line. Without a cable nothing can change.
4. **(sudo)** Give the adapter a static robot-network address, explicitly never the default route:
   ```bash
   IF=enx...      # the new name from step 2
   sudo nmcli con add type ethernet ifname $IF con-name g1-robot \
        ipv4.method manual ipv4.addresses 192.168.123.222/24 ipv4.never-default yes ipv4.ignore-auto-dns yes \
        ipv6.method disabled
   ```
5. Connect the cable to the robot (robot powered on). Check:
   ```bash
   ip route show default            # still only eno1
   ip route | grep 192.168.123      # 192.168.123.0/24 dev enx... (link only)
   ping -c 3 192.168.123.161        # G1 motion computer (Orin NX dev PC is .164)
   ping -c 3 8.8.8.8                # campus/internet still fine
   ```

**Undo at any time:** `sudo nmcli con delete g1-robot` and unplug the adapter.

The SONIC container runs with `--network host`, so it sees `enx...` directly. In the deploy command, use that
interface name in place of `enP8p1s0`.
