"""Damp the swing of the hanging pendulum with the reaction wheel.

Runs on the Raspberry Pi with the pi3hat (needs root). The pendulum hangs down
and is free to swing; nudge it by hand while the script runs.

Control law (torque mode: position = nan, kp_scale = kd_scale = 0):
  tau = k_d * body_rate - k_w * wheel_speed
body_rate is IMU gyro x (rad/s), the swing axis with the board mounted flat,
upside down (2026-12-05). wheel_speed is the moteus velocity (rad/s). The sign
comes from the wheel_swing.py drive logs of 2026-12-05: a positive motor torque
gives a negative body acceleration on gyro x, so k_d > 0 removes energy. The
k_w term keeps the wheel speed from drifting. --kd 0 logs a passive swing with
the same script.

Safety: maximum_torque cap, 0.1 s watchdog, abort + set_stop() on fault,
|wheel speed| > --abort-speed, body rotation > --abort-tilt deg from the start
(quaternion angle), Ctrl-C or any exception.

Usage (on the Pi, next to wheel_nudge.py):
  sudo .venv/bin/python swing_damp.py --dry-run
  sudo .venv/bin/python swing_damp.py [--kd 0.05] [--kw 0.001] [--duration 30]
"""
import argparse, asyncio, csv, math, sys, time

import moteus

from wheel_nudge import Abort, PERIOD_S, WATCHDOG_S, read_imu, rotation_deg
from wheel_swing import read_imu_rates

FIELDS = ["t_s", "mode", "fault", "position_rev", "velocity_rev_s", "torque_cmd_nm",
          "torque_nm", "q_current_a", "tilt_deg", "rate_x_dps", "rate_y_dps", "rate_z_dps"]


def control(args, rate_x_dps, wheel_rev_s):
    tau = args.kd * math.radians(rate_x_dps) - args.kw * wheel_rev_s * 2 * math.pi
    return max(-args.max_torque, min(args.max_torque, tau))


async def main(args):
    import moteus_pi3hat
    transport = moteus_pi3hat.Pi3HatRouter(servo_bus_map={args.bus: [args.id]})
    qr = moteus.QueryResolution()
    qr.q_current = moteus.F32
    controller = moteus.Controller(id=args.id, transport=transport, query_resolution=qr)
    R = moteus.Register

    v = (await asyncio.wait_for(controller.query(), 0.5)).values
    _, _, q0 = await read_imu(transport)
    print(f"moteus: mode {v[R.MODE]}, fault {v[R.FAULT]}, velocity {v[R.VELOCITY]:.3f} rev/s, "
          f"{v[R.VOLTAGE]:.1f} V, {v[R.TEMPERATURE]:.0f} C")
    print(f"plan: tau = {args.kd} * rate_x - {args.kw} * wheel_speed, cap {args.max_torque} Nm, "
          f"{args.duration} s; abort at |wheel| > {args.abort_speed} rev/s or tilt > {args.abort_tilt} deg")
    if v[R.FAULT] != 0 or abs(v[R.VELOCITY]) > 0.1:
        print("not stopped or faulted; refusing to run")
        return 1
    if q0 is None:
        print("no IMU attitude; refusing to run")
        return 1
    if args.dry_run:
        print("dry run: no command sent")
        return 0

    rows, start, result = [], time.perf_counter(), 0
    rate_x, wheel = 0.0, 0.0
    try:
        while (t := time.perf_counter() - start) < args.duration:
            tau = control(args, rate_x, wheel)
            r = await controller.set_position(
                position=math.nan, velocity=0.0, kp_scale=0.0, kd_scale=0.0,
                feedforward_torque=tau, maximum_torque=args.max_torque,
                watchdog_timeout=WATCHDOG_S, query=True)
            rv = r.values
            q, rates = await read_imu_rates(transport)
            tilt = rotation_deg(q0, q) if q else math.nan
            rows.append([round(t, 4), rv[R.MODE], rv[R.FAULT], rv[R.POSITION], rv[R.VELOCITY],
                         round(tau, 5), rv[R.TORQUE], rv[R.Q_CURRENT], tilt, *rates])
            if not math.isnan(rates[0]):
                rate_x = rates[0]
            wheel = rv[R.VELOCITY]
            if rv[R.FAULT] != 0:
                raise Abort(f"fault {rv[R.FAULT]}")
            if abs(wheel) > args.abort_speed:
                raise Abort(f"wheel speed {wheel:.2f} rev/s")
            if not tilt <= args.abort_tilt:
                raise Abort(f"tilt {tilt:.1f} deg")
            await asyncio.sleep(max(0.0, PERIOD_S - (time.perf_counter() - start - t)))
    except Abort as e:
        print(f"ABORT: {e}")
        result = 1
    finally:
        await controller.set_stop()

    final = (await controller.query()).values
    print(f"stopped: mode {final[R.MODE]}, fault {final[R.FAULT]}, velocity {final[R.VELOCITY]:.3f} rev/s")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    if rows:
        print(f"log: {args.out} ({len(rows)} rows); peak |rate_x| {max(abs(r[9]) for r in rows):.1f} dps, "
              f"peak |torque cmd| {max(abs(r[5]) for r in rows):.3f} Nm, "
              f"peak |wheel| {max(abs(r[4]) for r in rows):.2f} rev/s, "
              f"peak tilt {max(r[8] for r in rows):.1f} deg")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bus", type=int, default=1)
    p.add_argument("--id", type=int, default=1)
    p.add_argument("--kd", type=float, default=0.05, help="Nm per rad/s of body rate")
    p.add_argument("--kw", type=float, default=0.001, help="Nm per rad/s of wheel speed")
    p.add_argument("--duration", type=float, default=30.0, help="s")
    p.add_argument("--max-torque", type=float, default=0.15, help="Nm")
    p.add_argument("--abort-speed", type=float, default=10.0, help="rev/s")
    p.add_argument("--abort-tilt", type=float, default=45.0, help="deg, body rotation from start")
    p.add_argument("--out", default=f"/tmp/swing_damp-{time.strftime('%Y%m%d-%H%M%S')}.csv")
    p.add_argument("--dry-run", action="store_true")
    sys.exit(asyncio.run(main(p.parse_args())))
