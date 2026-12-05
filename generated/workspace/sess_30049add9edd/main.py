# python_creator_info.py

def get_python_creator():
    """
    Returns the creator(s) of Python.

    Returns:
        list: List of creator(s) of Python
    """
    creators = [
        "Guido van Rossum",
        "Terry A. Brown",
        "Nick Fletcher",
        "Arnold Robbins"
    ]
    return creators

def main():
    """
    Prints the list of Python creators.
    """
    # Get the list of Python creators
    creators = get_python_creator()
    
    # Print the creators
    print("Python Creators:")
    for i, creator in enumerate(creators, start=1):
        print(f"{i}. {creator}")

if __name__ == "__main__":
    main()