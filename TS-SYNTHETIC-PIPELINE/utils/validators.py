def validate_response(parsed_output):
    """
    Basic safety + structure check for Qwen output.
    """

    if parsed_output is None:
        return False

    if not isinstance(parsed_output, dict):
        return False

    # required keys check (based on your dataset design)
    required_keys = ["instruction", "response"]

    for key in required_keys:
        if key not in parsed_output:
            return False

    return True