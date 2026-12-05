import ollama

MODEL = "llama3.1"


def run_samarth_ai():
    print("Samart's Ai is ready to serve you Devill sir ")
    print("Devill Sir you can exit by writting exit.\n")

    while True:
        user_input = input("Devill sir :")

        if user_input.lower() == "exit":
            print("Samarth's Ai is shutting down Devill sir")
            break

        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are Samarth's AI, a helpful local offline AI assistant."
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ]
        )

        print("\nSamarth's AI:", response["message"]["content"])
        print()


if __name__ == "__main__":
    run_samarth_ai() 