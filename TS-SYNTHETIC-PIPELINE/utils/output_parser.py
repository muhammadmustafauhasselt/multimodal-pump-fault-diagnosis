import json
import re


def parse_output(raw_output):
    """
    Extracts JSON object from Qwen output safely.
    """

    try:
        # remove markdown code blocks if model returns them
        cleaned = raw_output.replace("```json", "").replace("```", "").strip()

        # find first JSON object
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)

        if not match:
            return None

        json_text = match.group(0)

        parsed = json.loads(json_text)

        return parsed

    except Exception:
        return None