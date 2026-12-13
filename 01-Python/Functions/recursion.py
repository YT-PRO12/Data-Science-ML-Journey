# Recursion


def factorial(n):
    """Return n! for a non-negative integer without accepting booleans."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("factorial expects a non-negative integer")
    if n < 0:
        raise ValueError("factorial is undefined for negative integers")
    if n <= 1:
        return 1
    return n * factorial(n - 1)


if __name__ == "__main__":
    print("Factorial:", factorial(5))
