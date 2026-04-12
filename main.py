from app.notepad import SmartNotepad


def main():
    npad = SmartNotepad()

    while True:
        cmd = input("\nCommand (add / search / ask / reset / exit): ")

        if cmd == "exit":
            break

        elif cmd == "add":
            text = input("Enter note: ")
            npad.add_note(text)
            print("Note added.")

        elif cmd == "reset":
            npad.reset()
            print("All data cleared.")

        elif cmd.startswith("ask "):
            query = cmd.replace("ask ", "")
            result = npad.ask(query)

            print("\nAnswer:\n", result["answer"])

            print("\nSources:")
            for i, c in enumerate(result["citations"]):
                print(f"[{i+1}] (note {c['note_id']}) {c['text']}")

        else:
            results = npad.search(cmd)

            for score, text in results:
                print(f"\n[score] {score:.3f}")
                print(text)


if __name__ == "__main__":
    main()

