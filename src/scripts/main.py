import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from src.orchestrator.agent_builder import AgentBuilder
from src.utils.nodes import Context
from langchain_core.messages import HumanMessage

_ = load_dotenv()

base_model = ChatGroq(
    api_key=os.getenv('GROQ_API_KEY'),  # type: ignore
    model=os.getenv('MODEL_NAME'),
    name='base_llm_mode',
    temperature=0.5,
)


def main():
    agent_builder = AgentBuilder()
    graph = agent_builder.createAgent_postgres()
    # user_query = 'What is the sum of 34 and -19. Give a detailed explanation of how you arrived at the final answer'

    exit_words = ['q', 'quit', 'exit']
    config = {'configurable': {'thread_id': '123'}}

    while True:
        user_query = input("\nEnter your query: ")

        if user_query.lower() in exit_words:
            break

        response = graph.invoke(
            input={'messages': [HumanMessage(content=user_query)]},
            config=config,
            context=Context(user_id='user123#')
            # stream_mode=""
        )

        response_content = response['messages'][-1].model_dump()['content']

        print(f"\nAI: {response_content}")


def test_db_connection():
    import psycopg2
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()

    def connect_to_postgres_db():
        """Connect to our PostgreSQL DB using psycopg2 package"""

        logger.info("Connecting to PostgreSQL Database...")

        try:
            conn = psycopg2.connect(
                host="localhost",
                port=3001,
                dbname=os.getenv("POSTGRES_DB"),
                user=os.getenv("POSTGRES_USER"),
                password=os.getenv("POSTGRES_PASSWORD")
            )

            logger.info('Connected to Postgres Database')
            return conn

        except psycopg2.Error as e:
            logger.error(e)
            raise

    conn = connect_to_postgres_db()
    
    cursor = conn.cursor()
    cursor.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public';")
    conn.commit()

if __name__ == '__main__':
    # test_db_connection()
    main()
