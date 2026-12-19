#!/usr/bin/env python3
"""
mpu6050.py — GY-521 MPU-6050 / MPU-6500 drop-in IMU driver over I2C.

Implements the same interface as imu.bmi088.BMI088 (configure(), read() -> (accel m/s^2,
gyro rad/s), close()) and reuses Mount / remap / measure_bias from imu.bmi088.

    python imu/mpu6050.py --selftest          # no hardware: fake chip
    python imu/mpu6050.py --ids               # probe 0x68 / 0x69
    python imu/mpu6050.py                     # stream, 50 Hz
    python imu/mpu6050.py --bias 5            # 5 s still, gyro bias
    python imu/mpu6050.py --level 5           # 5 s standing level -> mount.json
"""

import argparse
import math
import struct
import time

from imu.bmi088 import AXES, G, Mount, measure_bias, remap

ADDRS = (0x68, 0x69)
WHO_AM_I_REG = 0x75
VALID_IDS = {0x68: "MPU-6050", 0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255"}

PWR_MGMT_1 = 0x6B
CONFIG = 0x1A          # DLPF
GYRO_CONFIG = 0x1B
ACCEL_CONFIG = 0x1C
ACCEL_XOUT_H = 0x3B

# +/- 4g (8192 LSB/g), +/- 500 dps (65.5 LSB/dps), DLPF ~42 Hz
ACCEL_FS_4G = 0x08
ACCEL_SCALE_4G = G / 8192.0
GYRO_FS_500DPS = 0x08
GYRO_SCALE_500DPS = math.radians(1.0) / 65.5
DLPF_42HZ = 0x03


def probe(bus_no):
    """Probe 0x68 / 0x69 for MPU-6050/6500 WHO_AM_I."""
    from smbus2 import SMBus
    found = {}
    with SMBus(bus_no) as bus:
        for addr in ADDRS:
            try:
                who = bus.read_byte_data(addr, WHO_AM_I_REG)
                found[addr] = (who, who in VALID_IDS)
            except OSError:
                pass
    return found


class MPU6050:
    """Single-address I2C MPU-6050 / MPU-6500 driver. Units out: m/s^2, rad/s."""

    def __init__(self, bus=1, addr=None, axes=AXES, mount=None):
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.mount = Mount.load() if mount is None else mount
        if addr is None:
            hits = probe(bus)
            ok = [a for a, (v, valid) in hits.items() if valid]
            if not ok:
                raise RuntimeError(
                    f"MPU-6050/6500 not found on i2c-{bus}: answered {hits or 'nothing'} "
                    f"— check bus number, 3.3V/GND, SDA/SCL wiring"
                )
            addr = ok[0]
        self.addr = addr
        self.axes = axes
        self._acc_scale = ACCEL_SCALE_4G
        self._gyr_scale = GYRO_SCALE_500DPS

    def _read(self, reg, n=1):
        return bytes(self.bus.read_i2c_block_data(self.addr, reg, n))

    def _write(self, reg, val):
        self.bus.write_byte_data(self.addr, reg, val & 0xFF)

    def ids(self):
        return self._read(WHO_AM_I_REG)[0]

    def configure(self):
        who = self.ids()
        if who not in VALID_IDS:
            raise RuntimeError(
                f"Unexpected WHO_AM_I 0x{who:02X} at 0x{self.addr:02X} "
                f"(expected one of {', '.join(f'0x{k:02X}' for k in VALID_IDS)})"
            )
        # Wake chip, select PLL with X-axis gyro reference (more stable than internal RC)
        self._write(PWR_MGMT_1, 0x01)
        time.sleep(0.05)
        self._write(CONFIG, DLPF_42HZ)
        self._write(ACCEL_CONFIG, ACCEL_FS_4G)
        self._write(GYRO_CONFIG, GYRO_FS_500DPS)
        time.sleep(0.05)
        return who

    def read(self):
        """(accel m/s^2, gyro rad/s), both in the MODEL frame."""
        raw = self._read(ACCEL_XOUT_H, 14)
        ax, ay, az, _temp, gx, gy, gz = struct.unpack(">hhhhhhh", raw)
        accel = self.mount.apply(remap((ax * self._acc_scale, ay * self._acc_scale, az * self._acc_scale), self.axes))
        gyro = self.mount.apply(remap((gx * self._gyr_scale, gy * self._gyr_scale, gz * self._gyr_scale), self.axes))
        return accel, gyro

    def close(self):
        self.bus.close()


class FakeMPU6050:
    """Synthetic MPU-6050 for offline --selftest."""

    def __init__(self, tilt_deg=0.0):
        self._tilt = math.radians(tilt_deg)

    def configure(self):
        return 0x70

    def read(self):
        return (G * math.sin(self._tilt), 0.0, -G * math.cos(self._tilt)), (0.0, 0.0, 0.0)

    def close(self):
        pass


def open_imu(bus=1, imu_type="auto", acc_addr=None, gyro_addr=None):
    """Open either BMI088 or MPU6050/6500 with auto-detection."""
    if imu_type == "bmi088":
        from imu.bmi088 import BMI088
        return BMI088(bus, acc_addr, gyro_addr), "BMI088"
    if imu_type == "mpu6050":
        return MPU6050(bus, gyro_addr), "MPU6050"
    # auto: try BMI088 first, fall back to MPU6050/6500
    from imu.bmi088 import BMI088, probe as bmi_probe
    bmi_hits = bmi_probe(bus)
    if any(ok for _, ok in bmi_hits.values()):
        return BMI088(bus, acc_addr, gyro_addr), "BMI088"
    mpu_hits = probe(bus)
    if any(ok for _, ok in mpu_hits.values()):
        return MPU6050(bus, gyro_addr), "MPU6050"
    raise RuntimeError(
        f"No supported IMU found on i2c-{bus} (BMI088: {bmi_hits or 'none'}, MPU6050: {mpu_hits or 'none'})"
    )


def _selftest():
    chip = FakeMPU6050(tilt_deg=10.0)
    who = chip.configure()
    acc, gyr = chip.read()
    assert who == 0x70
    assert abs(acc[0] - G * math.sin(math.radians(10.0))) < 1e-6
    assert abs(acc[2] + G * math.cos(math.radians(10.0))) < 1e-6
    assert gyr == (0.0, 0.0, 0.0)
    chip.close()
    print("selftest: FakeMPU6050 configure/read/tilt: OK")
    return 0


def main():
    p = argparse.ArgumentParser(description="GY-521 MPU-6050/6500 reader & check")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--ids", action="store_true")
    p.add_argument("--i2c-bus", type=int, default=1)
    p.add_argument("--addr", type=lambda s: int(s, 0), default=None)
    p.add_argument("--bias", type=float, default=0.0, help="seconds still for gyro bias")
    p.add_argument("--level", type=float, default=0.0, help="seconds standing level -> mount.json")
    p.add_argument("--hz", type=float, default=50.0)
    a = p.parse_args()

    if a.selftest:
        return _selftest()
    if a.ids:
        hits = probe(a.i2c_bus)
        if not hits:
            print(f"nothing answered on i2c-{a.i2c_bus} at 0x68/0x69")
            return 1
        for addr, (who, ok) in hits.items():
            label = VALID_IDS.get(who, "unknown")
            print(f"  0x{addr:02X}: WHO_AM_I=0x{who:02X} ({label}) {'OK' if ok else '??'}")
        return 0

    chip = MPU6050(a.i2c_bus, a.addr, mount=Mount() if a.level > 0 else None)
    who = chip.configure()
    print(f"MPU @ 0x{chip.addr:02X} WHO_AM_I=0x{who:02X} ({VALID_IDS.get(who, '?')})")
    try:
        if a.bias > 0:
            bias = measure_bias(chip, a.bias, a.hz)
            print("gyro bias rad/s: " + " ".join(f"{b:+.4f}" for b in bias))
            return 0
        if a.level > 0:
            n = max(1, int(a.level * a.hz))
            sums = [0.0, 0.0, 0.0]
            for _ in range(n):
                acc, _ = chip.read()
                for i in range(3):
                    sums[i] += acc[i]
                time.sleep(1.0 / a.hz)
            avg = tuple(s / n for s in sums)
            m = Mount(avg, measured=time.strftime("%Y-%m-%d"))
            m.save()
            roll, pitch = m.tilt_deg()
            print(f"saved mount.json: rest=({avg[0]:+.2f}, {avg[1]:+.2f}, {avg[2]:+.2f}), tilt roll={roll:+.2f}° pitch={pitch:+.2f}°")
            return 0
        while True:
            acc, gyr = chip.read()
            print(f"accel {acc[0]:+6.2f} {acc[1]:+6.2f} {acc[2]:+6.2f} m/s^2   "
                  f"gyro {gyr[0]:+6.3f} {gyr[1]:+6.3f} {gyr[2]:+6.3f} rad/s")
            time.sleep(1.0 / a.hz)
    except KeyboardInterrupt:
        return 0
    finally:
        chip.close()


if __name__ == "__main__":
    raise SystemExit(main())
