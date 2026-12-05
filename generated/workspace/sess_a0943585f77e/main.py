def kth_smallest(arr, k):
    """
    Find the k-th smallest element in a sorted array.

    Args:
        arr (list): Sorted array.
        k (int): Index of the desired element (1-indexed).

    Returns:
        int: The k-th smallest element in the array.

    Raises:
        ValueError: If k is out of bounds.
    """
    if k < 1 or k > len(arr):
        raise ValueError("k is out of bounds")

    return kth_smallest_recursive(arr, k, start=0)


def kth_smallest_recursive(arr, k, start=0):
    """
    Recursive helper function for kth_smallest.

    Args:
        arr (list): Sorted array.
        k (int): Index of the desired element (1-indexed).
        start (int): Starting index for the recursive search.

    Returns:
        int: The k-th smallest element in the array.
    """
    if start == len(arr) - 1:
        if k == 1:
            return arr[start]
        else:
            raise ValueError("k is out of bounds")

    if k <= start + 1:
        return arr[start]

    return kth_smallest_recursive(arr, k - (start + 1), start)


if __name__ == "__main__":
    arr = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    k = 5
    result = kth_smallest(arr, k)
    print(f"The {k}th smallest element in the array is: {result}")