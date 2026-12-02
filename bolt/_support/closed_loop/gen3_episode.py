"""episode_runner entry for the gen3 SONIC zero-shot test (gen3 model agent, 2026-10-18; additive): everything zs_episode
registers (zsside camera, GC0 + stairs arms, posture oracle) + the v2 course GC2 (gen3_course_v2) + the gen3 arms
(gen3_methods). episode_runner itself is unchanged."""

import bolt  # noqa: F401  (puts every BOLT code folder on sys.path)
import os, sys

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = bolt.paths.ROOT
import zs_episode  # noqa: F401  (registers zsside cam, GC0, stairs arms, posture oracle into episode_runner)
import episode_runner as ER
import gen3_course_v2 as GC2

ER.SCENES.update(GC2.runner_scenes())
ER.BUILTIN["gen3_straight"] = "gen3_methods:StraightBOLTGen3"
ER.BUILTIN["gen3_stairs"] = "gen3_methods:StairsBOLTGen3"
if __name__ == "__main__":
    ER.main()
