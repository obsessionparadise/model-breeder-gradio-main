"""v3.0: every scheduler in the Generator list really becomes that scheduler, and can run a sampling loop."""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch, diffusers
import engine


class Pipe:
    def __init__(self, sched):
        self.scheduler = sched


def sdxl_like():
    return diffusers.EulerDiscreteScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                            beta_schedule='scaled_linear', timestep_spacing='leading', steps_offset=1)


class Schedulers(unittest.TestCase):
    def test_all_names_resolve_to_their_class_and_run(self):
        for name, entry in engine.SCHED_MAP.items():
            pipe = Pipe(sdxl_like())
            engine.set_scheduler(pipe, name)
            self.assertEqual(type(pipe.scheduler).__name__, entry[0], name)
            sch = pipe.scheduler
            sch.set_timesteps(8)
            x = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0))
            x = x * getattr(sch, 'init_noise_sigma', 1.0)
            for t in sch.timesteps:
                inp = sch.scale_model_input(x, t)
                x = sch.step(torch.zeros_like(inp), t, x).prev_sample
            self.assertTrue(torch.isfinite(x).all(), name)

    def test_karras_flag_is_reset_when_switching_away(self):
        pipe = Pipe(sdxl_like())
        engine.set_scheduler(pipe, 'DPM++ 2M Karras')
        self.assertTrue(pipe.scheduler.config.use_karras_sigmas)
        engine.set_scheduler(pipe, 'Euler')
        self.assertFalse(pipe.scheduler.config.use_karras_sigmas)
        engine.set_scheduler(pipe, 'Euler Trailing (for Lightning / Turbo)')
        self.assertEqual(pipe.scheduler.config.timestep_spacing, 'trailing')

    def test_unknown_name_falls_back_to_dpm2m_karras(self):
        pipe = Pipe(sdxl_like())
        engine.set_scheduler(pipe, 'nope')
        self.assertEqual(type(pipe.scheduler).__name__, 'DPMSolverMultistepScheduler')


if __name__ == '__main__':
    unittest.main()
