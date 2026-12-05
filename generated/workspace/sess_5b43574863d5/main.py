def get_name():
    """
    Function to get the user's name and validate it.
    """
    while True:
        name = input("Please enter your name: ")
        if name:
            if isinstance(name, str):
                return name
            else:
                print("Error: Please enter a string value.")
        else:
            print("Hello, Stranger!")

def main():
    """
    Main function that calls the get_name function and prints a greeting message.
    """
    name = get_name()
    print(f"Hello, {name}!")

if __name__ == "__main__":
    # Call the main function and print the result to stdout
    main()