from app.notepad import SmartNotepad


def main():
    npad = SmartNotepad(mode="tfidf")

    npad.add_note(1, "Machine learning allows computers to learn from data.")
    npad.add_note(2, "Cosine similarity compares vector angles in high dimensional space.")
    npad.add_note(3, "Semantic search uses embeddings to match meaning instead of keywords.")

    while True:
        cmd = input("\nCommand (search / mode tfidf / mode semantic): ")

        if cmd.startswith("mode"):
            _, mode = cmd.split()
            npad.set_mode(mode)
            print(f"Switched to {mode}")
            continue

        results = npad.search(cmd)

        for r in results:
            print(f"\n[{r['mode']}] {r['score']:.3f}")
            print(r["text"])


if __name__ == "__main__":
    main()
