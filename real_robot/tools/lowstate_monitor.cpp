// READ-ONLY G1 state monitor (xfeas real-G1 bring-up). Subscribes to rt/lowstate and prints joint positions, velocities,
// MEASURED torques (tau_est), motor temperatures, IMU tilt, the robot variant code and the Unitree remote's buttons.
// It creates NO publisher: it cannot command the robot. Use it to check the network link, the standing torques under
// Unitree's own controller / on the gantry, and that the kill-switch combo L2+B is decoded correctly.
//
//   lowstate_monitor <network_interface> [seconds=30] [csv_path]
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/hg/LowState_.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

using namespace unitree::robot;
using unitree_hg::msg::dds_::LowState_;

static const char* NAMES[29] = {
    "L_hip_pitch", "L_hip_roll", "L_hip_yaw", "L_knee", "L_ank_pitch", "L_ank_roll",
    "R_hip_pitch", "R_hip_roll", "R_hip_yaw", "R_knee", "R_ank_pitch", "R_ank_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "L_sh_pitch", "L_sh_roll", "L_sh_yaw", "L_elbow", "L_wr_roll", "L_wr_pitch", "L_wr_yaw",
    "R_sh_pitch", "R_sh_roll", "R_sh_yaw", "R_elbow", "R_wr_roll", "R_wr_pitch", "R_wr_yaw"};

static std::mutex mtx;
static LowState_ latest;
static std::atomic<long> n_msg{0};
static std::atomic<bool> killcombo_seen{false};

void handler(const void* msg) {
  const LowState_& s = *(const LowState_*)msg;
  {
    std::lock_guard<std::mutex> lk(mtx);
    latest = s;
  }
  n_msg++;
  const auto& wr = s.wireless_remote();
  const uint16_t btn = static_cast<uint16_t>(wr[2]) | (static_cast<uint16_t>(wr[3]) << 8);
  if (((btn >> 5) & 1u) && ((btn >> 9) & 1u)) killcombo_seen = true;  // same decode as the estop patch
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: %s <network_interface> [seconds] [csv]\n", argv[0]); return 1; }
  const std::string iface = argv[1];
  const double seconds = argc > 2 ? std::atof(argv[2]) : 30.0;
  std::ofstream csv;
  if (argc > 3) {
    csv.open(argv[3]);
    csv << "t,tick,mode_machine,roll,pitch";
    for (auto n : NAMES) csv << "," << n << "_q," << n << "_dq," << n << "_tau," << n << "_temp";
    csv << ",buttons\n";
  }
  ChannelFactory::Instance()->Init(0, iface);
  ChannelSubscriberPtr<LowState_> sub(new ChannelSubscriber<LowState_>("rt/lowstate"));
  sub->InitChannel(handler, 1);
  std::printf("[monitor] READ-ONLY on %s for %.0f s (no commands are sent)\n", iface.c_str(), seconds);

  const auto t0 = std::chrono::steady_clock::now();
  long last_n = 0;
  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (t > seconds) break;
    const long n = n_msg.load();
    if (n == 0) { std::printf("[monitor] %.1fs: no rt/lowstate yet (cable? interface? robot on?)\n", t); continue; }
    LowState_ s;
    { std::lock_guard<std::mutex> lk(mtx); s = latest; }
    const auto& rpy = s.imu_state().rpy();
    const auto& wr = s.wireless_remote();
    const uint16_t btn = static_cast<uint16_t>(wr[2]) | (static_cast<uint16_t>(wr[3]) << 8);
    const bool L2 = (btn >> 5) & 1u, B = (btn >> 9) & 1u;
    std::printf("\n[monitor] %.1fs  rate %.0f Hz  mode_machine %u  roll %+.1f pitch %+.1f deg  buttons 0x%04x  L2=%d B=%d%s%s\n",
                t, (n - last_n) / 0.5, s.mode_machine(), rpy[0] * 57.2958, rpy[1] * 57.2958, btn, L2, B,
                (L2 && B) ? "  <== KILL COMBO L2+B" : "", killcombo_seen ? "  (kill combo seen)" : "");
    last_n = n;
    float tau_abs_max = 0;
    int i_max = 0;
    for (int i = 0; i < 29; i++) {
      const auto& m = s.motor_state()[i];
      if (std::fabs(m.tau_est()) > tau_abs_max) { tau_abs_max = std::fabs(m.tau_est()); i_max = i; }
      if (i < 15)   // legs + waist every print; arms are in the csv
        std::printf("  %-12s q %+6.3f  dq %+6.2f  tau %+6.2f Nm  T %2d C\n", NAMES[i], m.q(), m.dq(), m.tau_est(),
                    (int)m.temperature()[0]);
    }
    std::printf("  max |tau| %.2f Nm at %s\n", tau_abs_max, NAMES[i_max]);
    if (csv.is_open()) {
      csv << t << "," << s.tick() << "," << (int)s.mode_machine() << "," << rpy[0] << "," << rpy[1];
      for (int i = 0; i < 29; i++) {
        const auto& m = s.motor_state()[i];
        csv << "," << m.q() << "," << m.dq() << "," << m.tau_est() << "," << (int)m.temperature()[0];
      }
      csv << "," << btn << "\n";
    }
  }
  std::printf("[monitor] done, %ld messages; kill combo seen: %s\n", n_msg.load(), killcombo_seen ? "YES" : "no");
  return 0;
}
