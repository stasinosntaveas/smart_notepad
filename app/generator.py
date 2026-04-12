from openai import OpenAI


class Generator:
    def __init__(self):
        self.client = OpenAI()

    def generate(self, query, contexts):
        context_text = "\n\n".join(contexts)

        prompt = f"""
You are a helpful assistant.

Answer ONLY using the context below.

Context:
{context_text}

Question:
{query}

If the context is insufficient, say you don't know.

Answer:
"""

        response = self.client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        return response.choices[0].message.content

