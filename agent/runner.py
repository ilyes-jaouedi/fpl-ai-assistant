import asyncio
import uuid
from google.genai import types

from agent import fpl_agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

import dotenv
dotenv.load_dotenv()

async def main():
    """
    Main function to run a command-line chat interface for the FPL agent.
    """
    session_service = InMemorySessionService()
    runner = Runner(agent=fpl_agent, app_name="fpl_app", session_service=session_service)

    # Generate a unique session ID for this chat session
    session_id = str(uuid.uuid4())
    user_id = "cli_user"
    
    await session_service.create_session(
        app_name="fpl_app", user_id=user_id, session_id=session_id
    )

    print("FPL Chat Agent Initialized. Type 'exit' to end the conversation.")
    print("Ask me for transfer advice, player points predictions, or fixture analysis!")
    print("-" * 30)

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("Ending chat. Goodbye!")
                break

            user_message = types.Content(role='user', parts=[types.Part(text=user_input)])
            
            print("\n--- Agent Turn ---")
            final_text_response = ""
            async for event in runner.run_async(
                user_id=user_id, session_id=session_id, new_message=user_message
            ):
                if not event.content or not event.content.parts:
                    continue
                
                part = event.content.parts[0]
                if hasattr(part, 'function_call') and part.function_call:
                    print(f"[Event] Tool Call: {part.function_call.name}")
                elif hasattr(part, 'function_response') and part.function_response:
                    print(f"[Event] Tool Response: {part.function_response.name}")
                
                if event.is_final_response() and hasattr(part, 'text') and part.text:
                    final_text_response = part.text

            print(f"\nFPL Agent: {final_text_response}")
            print("--- End Turn ---")
            print("-" * 30)

        except (KeyboardInterrupt, EOFError):
            print("\nEnding chat. Goodbye!")
            break

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nChat interrupted by user.")
