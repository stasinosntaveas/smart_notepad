from app.notepad import SmartNotepad

def main():
    npad = SmartNotepad()

    while True:
        cmd = input("\nCommand (add / search / exit / reset): ")

        if cmd == "exit":
            break

        elif cmd == "add":
            text = input("Enter note: ")
            npad.add_note(text)
            print("Note added.")

        elif cmd == "reset":
            npad.reset()
            print("All data cleared.")

        else:
            results = npad.search(cmd)

            for score, text in results:
                print(f"\n[score] {score:.3f}")
                print(text)


if __name__ == "__main__":
    main()
