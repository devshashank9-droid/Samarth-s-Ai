def is_palindrome(s: str) -> bool:
    """
    Checks if a given string is a palindrome.

    Args:
        s (str): The input string to check.

    Returns:
        bool: True if the string is a palindrome, False otherwise.
    """
    # Remove any non-alphanumeric characters and convert to lowercase
    cleaned_s = ''.join(c for c in s if c.isalnum()).lower()
    
    # Compare the cleaned string with its reverse
    return cleaned_s == cleaned_s[::-1]


def main():
    # Test cases
    test_cases = [
        ("radar", True),
        ("hello", False),
        ("A man, a plan, a canal: Panama", True),
        ("Was it a car or a cat I saw?", True),
        ("No 'x' in Nixon", True),
        ("", True),
    ]

    for s, expected in test_cases:
        result = is_palindrome(s)
        print(f"'{s}' is a palindrome: {result} (expected: {expected})")


if __name__ == "__main__":
    main()