from mem0 import AsyncMemory

from src.utils import load_csv_data


async def seed_user_preferences(memory: AsyncMemory) -> None:
    """Store the demo preferences from users.csv exactly as written (no LLM call)."""
    for user in load_csv_data("data/users.csv"):
        for preference in user["preferences"]:
            await memory.add(
                [{"role": "user", "content": preference}],
                user_id=str(user["id"]),
                infer=False,
            )
