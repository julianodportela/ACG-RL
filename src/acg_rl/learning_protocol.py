"""Native prompt and final-answer correctness contract for the ten-update pilot."""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from acg_rl.pilot_prompt_check import NativeAnswerProtocol
from acg_rl.protocol import SolverProtocol
from acg_rl.tasks import parse_answer

PROTOCOL_VERSIONS = ("solver-pilot-v3", "screen-v1", "curriculum-v1")


@dataclass(frozen=True)
class LearningProtocol(NativeAnswerProtocol):
    version: str = "solver-pilot-v3"

    def __post_init__(self):
        if self.version not in PROTOCOL_VERSIONS:
            raise ValueError("Unknown learning protocol version")
        SolverProtocol(**dict(asdict(self), version="solver-pilot-v2"))

    @property
    def sha256(self):
        implementation = b"".join(
            (Path(__file__).parent / name).read_bytes()
            for name in ("learning_protocol.py", "pilot_prompt_check.py")
        )
        return hashlib.sha256(super().sha256.encode() + implementation).hexdigest()

    def score(self, text, target, config):
        diagnostics = super().score(text, target, config)
        # Select independently of the target. A native reasoning block ends at
        # its last close, including redundant closes. Answer-only responses are
        # also extractable. An unclosed reasoning block has no final segment.
        boundary = text.rfind("</think>")
        final = text[boundary + len("</think>") :] if boundary >= 0 else text
        if "<think>" in final:
            final = ""
        answers = list(re.finditer(r"<answer>(.*?)</answer>", final, flags=re.DOTALL))
        try:
            code = parse_answer(answers[-1].group(0), config) if answers else None
        except ValueError:
            code = None
        correct = code == tuple(target) if code is not None else None
        return dict(
            protocol_version=self.version,
            protocol_sha256=self.sha256,
            strict_format_diagnostics=diagnostics,
            format_valid=diagnostics["format_valid"],
            thinking_structure_valid=diagnostics["thinking_structure_valid"],
            thinking_closed=boundary >= 0,
            thinking_open_tags=text.count("<think>"),
            thinking_close_tags=text.count("</think>"),
            answer_parseable=code is not None,
            final_answer_tags=final.count("<answer>"),
            parsed_final_code=list(code) if code is not None else None,
            answer_correct=correct,
            reward=float(code is not None and correct),
        )
