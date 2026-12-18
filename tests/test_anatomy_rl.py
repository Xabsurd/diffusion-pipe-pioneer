import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn

from tools.train_anatomy_rl import train
from utils.anatomy_reward import (
    AnatomyPrompt, ChatCompletionsJudge, JudgePair, anatomy_reward, audit_reward_pairs,
    effective_reward, parse_ratings, pending_reviews, score_candidate, score_image,
    validate_judge_config,
)
from utils.anatomy_rl import forward_noise, group_probabilities, nft_loss
from utils.krea2_rl import Krea2RLPolicy, forward_layers


def ratings(**overrides):
    return {
        "people": 1, "body": 4, "hands": 4, "feet": None, "face": 4,
        "prompt_alignment": 4, "notes": "", **overrides,
    }


class RewardTests(unittest.TestCase):
    def test_visibility_count_and_manual_override(self):
        prompt = AnatomyPrompt("One human with visible hands", 1, ("body", "hands", "face"))
        perfect = anatomy_reward(prompt, ratings())
        self.assertAlmostEqual(perfect, 1)
        self.assertLess(anatomy_reward(prompt, ratings(hands=None)), perfect)
        self.assertLess(anatomy_reward(prompt, ratings(hands=1)), perfect)
        self.assertLess(anatomy_reward(prompt, ratings(people=2)), perfect)
        self.assertEqual(anatomy_reward(prompt, ratings(people=0)), 0)
        self.assertEqual(effective_reward(prompt, {"ratings": ratings(), "reward_override": 0}), 0)
        with self.assertRaises(ValueError):
            effective_reward(prompt, {"ratings": ratings(), "reward_override": float("nan")})

    def test_chat_judge_sends_image_and_parses_response(self):
        import base64
        import io

        response = {"choices": [{"message": {"content": json.dumps(ratings())}}]}
        judge = ChatCompletionsJudge({"model": "local-vision"})
        def server(request, timeout):
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "local-vision")
            content = payload["messages"][0]["content"]
            encoded = content[0]["image_url"]["url"].split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                self.assertEqual(image.size, (8, 8))
            self.assertEqual(content[1]["text"], "judge anatomy")
            return io.BytesIO(json.dumps(response).encode())

        with patch("urllib.request.urlopen", side_effect=server):
            result = parse_ratings(judge(Image.new("RGB", (8, 8)), "judge anatomy"))
        self.assertEqual(result["hands"], 4)

    def test_custom_api_options_and_environment_key(self):
        import io
        import os

        config = {
            "backend": "chat_completions", "model": "cloud-vision",
            "base_url": "https://vision.example/v1/", "api_key_env": "TEST_ANATOMY_JUDGE_KEY",
            "token_limit_field": "max_completion_tokens", "max_new_tokens": 1024,
            "send_temperature": False, "image_detail": "high",
            "request_options": {"reasoning_effort": "low"},
        }
        validate_judge_config(config)
        judge = ChatCompletionsJudge(config)
        response = {"choices": [{"message": {"content": [{"type": "text", "text": json.dumps(ratings())}]}}]}

        def server(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(request.full_url, "https://vision.example/v1/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
            self.assertEqual(body["max_completion_tokens"], 1024)
            self.assertNotIn("temperature", body)
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertEqual(body["messages"][0]["content"][0]["image_url"]["detail"], "high")
            return io.BytesIO(json.dumps(response).encode())

        with patch.dict(os.environ, {"TEST_ANATOMY_JUDGE_KEY": "test-key"}):
            with patch("urllib.request.urlopen", side_effect=server):
                self.assertEqual(parse_ratings(judge(Image.new("RGB", (8, 8)), "judge anatomy"))["hands"], 4)
        with self.assertRaises(ValueError):
            validate_judge_config({**config, "request_options": {"messages": []}})

    def test_dual_judge_review_and_audit(self):
        prompt = AnatomyPrompt("A person with visible hands", 1, ("body", "hands"))
        good = lambda image, instruction: json.dumps(ratings(hands=4))
        bad = lambda image, instruction: json.dumps(ratings(hands=0))
        judge = JudgePair(good, bad, 0.2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "sample.png"
            Image.new("RGB", (8, 8)).save(path)
            row = {"image": path.name, **score_candidate(judge, path, prompt)}
            self.assertTrue(row["judge_disagreement"])
            self.assertAlmostEqual(row["automatic_reward"], (row["primary_reward"] + row["secondary_reward"]) / 2)
            self.assertAlmostEqual(effective_reward(prompt, row), row["automatic_reward"])
            self.assertEqual(pending_reviews([row], {}), [path.name])
            self.assertEqual(pending_reviews([row], {"review_on_disagreement": False}), [])
            row["reward_override"] = 0.2
            self.assertEqual(pending_reviews([row], {}), [])
            self.assertEqual(effective_reward(prompt, row), 0.2)

            other = {"image": "other.png", "reward_override": 0.9,
                     "automatic_reward": 0.95, "primary_reward": 0.5, "secondary_reward": 1.0}
            round_dir = root / "round-00001"
            round_dir.mkdir()
            (round_dir / "scores.json").write_text(json.dumps([row, other]))
            audit = audit_reward_pairs(root)
            self.assertEqual(audit["automatic_reward"]["agree"], 1)
            self.assertEqual(audit["primary_reward"]["disagree"], 1)
            self.assertEqual(audit["secondary_reward"]["agree"], 1)

    def test_invalid_response_is_retried(self):
        prompt = AnatomyPrompt("One face", 1, ("face",))
        with self.assertRaises(ValueError):
            parse_ratings(json.dumps(ratings(hands=True)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            Image.new("RGB", (8, 8)).save(path)
            responses = iter(["not json", json.dumps(ratings(face=2))])
            self.assertEqual(score_image(lambda image, instruction: next(responses), path, prompt)["face"], 2)


class DiffusionNFTTests(unittest.TestCase):
    def test_group_and_flow_endpoints(self):
        probabilities = group_probabilities([0.1, 0.5, 0.9], 0.5)
        torch.testing.assert_close(probabilities, torch.tensor([0.1, 0.5, 0.9]))
        torch.testing.assert_close(group_probabilities([0.4, 0.4]), torch.tensor([0.5, 0.5]))
        clean, noise = torch.ones(2, 3, 2), torch.zeros(2, 3, 2)
        torch.testing.assert_close(forward_noise(clean, noise, torch.tensor([0., 1.])),
                                   torch.stack((clean[0], noise[1])))

    def test_positive_negative_gradients_and_frozen_reference(self):
        clean = torch.ones(1, 2, 2)
        noisy = torch.zeros_like(clean)
        t = torch.tensor([0.5])
        old = torch.zeros_like(clean, requires_grad=True)
        reference = torch.zeros_like(clean, requires_grad=True)
        gradients = []
        for probability in (0., 0.5, 1.):
            current = torch.zeros_like(clean, requires_grad=True)
            loss = nft_loss(current, old, reference, noisy, clean, t, torch.tensor([probability]))
            loss.backward()
            gradients.append(current.grad.clone())
        torch.testing.assert_close(gradients[0], -gradients[2])
        torch.testing.assert_close(gradients[1], torch.zeros_like(clean))
        self.assertGreater(gradients[2].mean(), 0)
        self.assertIsNone(old.grad)
        self.assertIsNone(reference.grad)


class TinyPolicy:
    """Exercise rollout, scoring, optimization and checkpoint logic on CPU."""

    def __init__(self):
        self.parameters = {"weight": nn.Parameter(torch.zeros(1))}

    def snapshot(self):
        return {name: p.detach().clone() for name, p in self.parameters.items()}

    @torch.no_grad()
    def set_snapshot(self, state):
        self.parameters["weight"].copy_(state["weight"])

    def inference(self):
        pass

    def training(self):
        pass

    def drain_swaps(self):
        pass

    def sample(self, prompt, seed):
        return torch.full((1, 1, 2, 2), float(seed % 2) * 2 - 1)

    def predict(self, latent, timestep, prompt, training=False):
        return torch.ones_like(latent) * self.parameters["weight"]

    def decode(self, latents, destinations):
        for latent, path in zip(latents, destinations):
            color = (255, 0, 0) if latent.mean() > 0 else (0, 0, 0)
            Image.new("RGB", (8, 8), color).save(path)

    def export(self, directory):
        directory.mkdir(exist_ok=True)
        torch.save(self.snapshot(), directory / "adapter.pt")


class TrainingLoopTests(unittest.TestCase):
    def test_score_only_resume_manual_override_updates_and_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            config_path = directory / "source.toml"
            config_path.write_text("# test")
            run_dir = directory / "run"
            run_dir.mkdir()
            prompt = AnatomyPrompt("A person in view", 1, ("body", "hands"))
            rl = {
                "seed": 1, "group_size": 2, "train_timesteps": 1, "sampling_shift": 1.15,
                "reward_scale": 0.25, "learning_rate": 0.01, "beta": 1.0,
                "reference_weight": 0.05, "gradient_clipping": 1.0, "old_policy_ema": 0.5,
                "rounds": 1, "save_every": 1,
            }
            config = {"rl": rl, "reward": {"require_review": True}}
            def judge(image, instruction):
                return json.dumps(ratings(hands=4 if image.getpixel((0, 0))[0] > 0 else 0))

            args = SimpleNamespace(resume=False, score_only=True, evaluate=False, review=False,
                                   rounds=None, config=config_path)
            policy = TinyPolicy()
            train(policy, judge, config, [prompt], run_dir, "test", args, [])
            file = run_dir / "round-00001" / "scores.json"
            rows = json.loads(file.read_text())
            rows[0]["reward_override"] = 0.9
            file.write_text(json.dumps(rows))
            self.assertEqual(policy.parameters["weight"].item(), 0)

            args.resume, args.score_only = True, False
            resumed = TinyPolicy()
            with patch.object(resumed, "sample", side_effect=AssertionError("rollout was regenerated")):
                train(resumed, judge, config, [prompt], run_dir, "test", args, [])
                self.assertEqual(resumed.parameters["weight"].item(), 0)
                self.assertEqual(torch.load(run_dir / "checkpoint.pt", weights_only=True)["completed"], 0)
                rows[1]["reviewed"] = True
                file.write_text(json.dumps(rows))
                train(resumed, judge, config, [prompt], run_dir, "test", args, [])
            self.assertNotEqual(resumed.parameters["weight"].item(), 0)
            state = torch.load(run_dir / "checkpoint.pt", weights_only=True)
            self.assertEqual(state["completed"], 1)
            self.assertEqual(state["reference"]["weight"].item(), 0)
            torch.testing.assert_close(state["old"]["weight"], 0.5 * state["current"]["weight"])
            self.assertTrue((run_dir / "adapter-00001" / "adapter.pt").exists())
            metrics = json.loads((run_dir / "round-00001" / "metrics.json").read_text())
            self.assertEqual(metrics["rewards"][0], 0.9)
            self.assertTrue(metrics["updated"])


class Krea2LayerTests(unittest.TestCase):
    def test_native_layers_and_lora_backpropagate_with_checkpointing(self):
        # Import the trainer namespace before ComfyUI's own top-level utils.
        import utils.common
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "submodules" / "ComfyUI"))
        import comfy.cli_args
        comfy.cli_args.args.cpu = True

        from comfy.ldm.krea2.model import SingleStreamDiT
        from models.krea2 import Krea2Pipeline
        from utils.offloading import ModelOffloader

        model = SingleStreamDiT(
            features=32, tdim=16, txtdim=16, heads=2, kvheads=2, multiplier=1,
            layers=2, patch=2, channels=16, txtlayers=2, txtheads=2, txtkvheads=2,
            dtype=torch.float32, device="cpu", operations=nn,
        )
        for parameter in model.parameters():
            nn.init.normal_(parameter, std=0.03)
        pipeline = object.__new__(Krea2Pipeline)
        pipeline.diffusion_model = model
        pipeline.offloader = ModelOffloader("dummy", [], 0, 0, True, torch.device("cpu"), True)
        pipeline.configure_adapter({"type": "lora", "rank": 2, "alpha": 2,
                                    "dropout": 0.0, "dtype": torch.float32})
        layers = pipeline.to_layers()
        clean = torch.randn(1, 16, 1, 4, 4)
        t = torch.tensor([0.5])
        noisy = forward_noise(clean, torch.randn_like(clean), t)
        context = torch.randn(1, 3, 32)
        mask = torch.ones(1, 3, dtype=torch.bool)
        inputs = (noisy, t, context, mask)
        with torch.no_grad():
            old = forward_layers(layers, inputs, pipeline.checkpointable_layers, False)
        output = forward_layers(layers, (noisy.requires_grad_(), *inputs[1:]),
                                pipeline.checkpointable_layers, True)
        torch.testing.assert_close(output, old)
        loss = nft_loss(output, old, old, noisy, clean, t, torch.ones(1))
        loss.backward()
        trainable_grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in trainable_grads))
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))

        policy = object.__new__(Krea2RLPolicy)
        policy.pipeline = pipeline
        policy.parameters = {p.original_name: p for p in model.parameters() if p.requires_grad}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "export"
            with torch.no_grad():
                for parameter in policy.parameters.values():
                    parameter.add_(0.01 * parameter.grad)
                expected = policy.snapshot()
                policy.export(path)
                for parameter in policy.parameters.values():
                    parameter.zero_()
                pipeline.load_adapter_weights(path)
                for name, parameter in policy.parameters.items():
                    torch.testing.assert_close(parameter, expected[name].bfloat16().float())


if __name__ == "__main__":
    unittest.main()
