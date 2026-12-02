#!/usr/bin/env python3
"""
xfeas safety patch for gear_sonic_deploy (applied to OUR staged copy only; NVIDIA's files are not touched).

1. Kill switch: Unitree remote L2 + B (button bits 5 and 9 of wireless_remote bytes 2-3, gamepad.hpp xKeySwitchUnion)
   -> damping LATCHED. Checked in LowStateHandler, i.e. on every robot state message, independent of the input /
   control / planner threads. Stays on until the program exits (press O).
2. Damping is written by the 2 ms command-writer thread (LowCommandWriter) in place of the policy command:
   kp = 0, kd = 8 on all motors (= SONIC's own CreateDampingCommand values).
3. Same for the existing stop flag (keyboard O / remote Select): damping is written from the next writer tick,
   instead of only after Stop() has joined all threads.

    python3 estop_patch.py <path>/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp     (idempotent)
"""
import sys

MARK = "xfeas estop"
p = sys.argv[1]
s = open(p).read()
if MARK in s:
    print(f"[estop_patch] already applied: {p}")
    sys.exit(0)


def sub(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, f"anchor found {n}x (expected {count}): {old[:80]!r}"
    s = s.replace(old, new)


# 1. latched flag (member next to the ankle-mode member)
sub("    Mode mode_pr_;         ///< Ankle control mode (series PR vs. parallel AB).\n",
    "    Mode mode_pr_;         ///< Ankle control mode (series PR vs. parallel AB).\n"
    "    std::atomic<bool> estop_latched_{false};  ///< xfeas estop: L2+B on the Unitree remote -> damping latched\n")

# 2. check the remote on every LowState (after the CRC check, before the motor-state check)
sub("      // Check motor error states (prints only on transitions)\n",
    "      // xfeas estop: Unitree remote L2 + B -> latched damping (bits 5, 9 of the 16-bit button word at bytes 2-3)\n"
    "      {\n"
    "        const auto& wr = low_state.wireless_remote();\n"
    "        const uint16_t btn = static_cast<uint16_t>(wr[2]) | (static_cast<uint16_t>(wr[3]) << 8);\n"
    "        if (((btn >> 5) & 1u) && ((btn >> 9) & 1u) && !estop_latched_.exchange(true)) {\n"
    "          std::cout << \"[BOLT ESTOP] L2+B -> DAMPING LATCHED (kp=0, kd=8 every writer tick). Press O to exit.\" << std::endl;\n"
    "        }\n"
    "      }\n"
    "\n"
    "      // Check motor error states (prints only on transitions)\n")

# 3. the 2 ms writer: damping wins over the policy command when latched or stopping
sub("      LowCmd_ dds_low_command;\n"
    "      dds_low_command.mode_pr() = static_cast<uint8_t>(mode_pr_);\n"
    "      dds_low_command.mode_machine() = mode_machine_;\n",
    "      LowCmd_ dds_low_command;\n"
    "      dds_low_command.mode_pr() = static_cast<uint8_t>(mode_pr_);\n"
    "      dds_low_command.mode_machine() = mode_machine_;\n"
    "\n"
    "      // xfeas estop: damping-only command on every tick once latched (L2+B) or stopping (O / Select)\n"
    "      if (estop_latched_.load() || operator_state.stop) {\n"
    "        for (size_t i = 0; i < G1_NUM_MOTOR; i++) {\n"
    "          dds_low_command.motor_cmd().at(i).mode() = 1;\n"
    "          dds_low_command.motor_cmd().at(i).tau() = 0.0f;\n"
    "          dds_low_command.motor_cmd().at(i).q() = 0.0f;\n"
    "          dds_low_command.motor_cmd().at(i).dq() = 0.0f;\n"
    "          dds_low_command.motor_cmd().at(i).kp() = 0.0f;\n"
    "          dds_low_command.motor_cmd().at(i).kd() = 8.0f;\n"
    "        }\n"
    "        dds_low_command.crc() = Crc32Core((uint32_t*)&dds_low_command, (sizeof(dds_low_command) >> 2) - 1);\n"
    "        lowcmd_publisher_->Write(dds_low_command);\n"
    "        return;\n"
    "      }\n")

if "#include <atomic>" not in s:
    i = s.index("#include")
    s = s[:i] + "#include <atomic>  // xfeas estop\n" + s[i:]

open(p, "w").write(s)
print(f"[estop_patch] applied: {p}")
