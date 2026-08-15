import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = (
    ROOT / "autonomous-agent-prediction-beta" / "submissions" / "01_baseline" / "agent"
)


class AgentLayoutTests(unittest.TestCase):
    def test_required_agent_files_exist(self):
        required = [
            AGENT_ROOT / "agent.yaml",
            AGENT_ROOT / "prompts" / "system.md",
            AGENT_ROOT / "configs" / "sampling.yaml",
            AGENT_ROOT / "skills" / "data-audit" / "SKILL.md",
            AGENT_ROOT / "skills" / "data-audit" / "scripts" / "audit_dataset.py",
            AGENT_ROOT / "skills" / "tabular-modeling" / "SKILL.md",
            AGENT_ROOT / "skills" / "tabular-modeling" / "scripts" / "train_candidates.py",
            AGENT_ROOT / "skills" / "tabular-modeling" / "scripts" / "feature_engineering.py",
            AGENT_ROOT / "skills" / "tabular-modeling" / "scripts" / "search_candidates.py",
            AGENT_ROOT / "skills" / "submission-check" / "SKILL.md",
            AGENT_ROOT
            / "skills"
            / "submission-check"
            / "scripts"
            / "validate_submission.py",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        self.assertEqual(missing, [])

    def test_agent_config_keeps_current_model_and_safe_references(self):
        config = (AGENT_ROOT / "agent.yaml").read_text(encoding="utf-8")
        self.assertRegex(config, r"(?m)^model:\s+\S+")
        self.assertIn("instruction: !include prompts/system.md", config)
        self.assertNotIn("../", config)
        self.assertNotIn("solution.csv", config)

    def test_submission_archive_does_not_contain_solution_or_secrets(self):
        forbidden_names = {".env", "kaggle.json", "solution.csv"}
        forbidden_patterns = ("KGAT_", "OPENAI_API_KEY=", "LLM_API_KEY=")
        for path in AGENT_ROOT.rglob("*"):
            if not path.is_file():
                continue
            self.assertNotIn(path.name, forbidden_names, str(path))
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in forbidden_patterns:
                self.assertNotIn(pattern, content, f"{pattern} found in {path}")


if __name__ == "__main__":
    unittest.main()
