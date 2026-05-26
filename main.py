from dotenv import load_dotenv
load_dotenv()
from crewai import Agent, Task, Crew, Process
from crewai_tools import (
    SerperDevTool,
    ScrapeWebsiteTool,
    FileReadTool,
)

from Gemini_free_llm import gemini_free_llm
import os, logging, time

# Set up logging to file and console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Validation function to ensure outputs are not empty and have sufficient content
def validate_output(output, stage_name):

    if output is None:
        raise Exception(f"{stage_name} FAILED: output is None")

    if len(output.strip()) < 50:
        raise Exception(
            f"{stage_name} FAILED: output too short"
        )

    logger.info(f"{stage_name} validation passed.")



# Function to run a crew with retries and exponential backoff in case of failures
def run_with_retry(crew, inputs=None, retries=3):

    for attempt in range(retries):

        try:

            logger.info(
                f"Attempt {attempt + 1}/{retries}"
            )

            result = crew.kickoff(inputs=inputs)

            return result

        except Exception as e:

            logger.error(str(e))

            if attempt < retries - 1:

                wait_time = 10 * (attempt + 1)

                logger.info(
                    f"Waiting {wait_time}s before retry..."
                )

                time.sleep(wait_time)

            else:

                logger.error("ALL RETRIES FAILED")
                raise

# Create tools
search_tool = SerperDevTool()
scrape_tool = ScrapeWebsiteTool()

# Create agent = web researcher
web_researcher = Agent(
    role="Web Researcher",
    goal=(
        "Find high-quality web sources relevant "
        "to the essay topic."
    ),
    backstory=(
        "You are an expert researcher skilled at "
        "finding insightful and credible sources."
    ),
    tools=[search_tool, scrape_tool],
    llm=gemini_free_llm,
    verbose=True,
)


# Create agent = source curator
source_curator = Agent(
    role="Source Curator",
    goal=(
        "Select the most relevant and philosophically coherent "
        "sources for the essay."
    ),
    backstory=(
        "You specialize in organizing research materials "
        "into coherent intellectual frameworks."
    ),
    llm=gemini_free_llm,
    verbose=True,
)


# Create agent = editor
editor = Agent(
    role="Editor",
    goal=(
        "Ensure the essay has a coherent thesis, "
        "strong argumentation, and intellectual depth."
    ),
    backstory=(
        "You are a senior editor specializing in "
        "law, ethics, and philosophy."
    ),
    llm=gemini_free_llm,
    verbose=True,
)


# Create agent = essay writer
writer = Agent(
    role="Essay Writer",
    goal="Write elegant, intellectually rigorous essays.",
    backstory=(
        "You synthesize complex ideas into compelling prose."
    ),
    llm=gemini_free_llm,
    verbose=True,
)


essay_topic = "Can football (soccer) be considered a form of art? Explore the philosophical and aesthetic dimensions of football as a cultural phenomenon, including its aesthetic qualities, its role in society, and the expressions of fandom."

# Create web research task
research_task = Task(
    description=(
        "Find 5 to 10 web sources.\n\n"
        "For the essay topic:\n\n"
        f"{essay_topic}\n\n"
        "Format EXACTLY like this:\n\n"

        "SOURCE 1\n"
        "TITLE: ...\n"
        "URL: ...\n"
        "SUMMARY: ...\n"
        "EXCERPTS: ...\n\n"

        "SOURCE 2\n"
        "..."
    ),
    expected_output="Structured source list.",
    agent=web_researcher,
)


# create source curation task
all_sources = ""
curation_task = Task(
    description="""
    Review these research sources:

    {research_materials}

    Select the BEST sources for the essay.

    For each selected source explain:
    - why it matters
    - what argument it supports
    - whether it aligns with the essay thesis

    Also identify:
    - the central thesis
    - major tensions
    - strongest supporting evidence
    """,
    expected_output=(
        "A curated research report with selected sources "
        "and editorial recommendations."
    ),
    agent=source_curator,
)



# create editorial task
editorial_task = Task(
    description=(
        "Develop the thesis and structure for the essay."
    ),
    expected_output=(
        "An essay blueprint with thesis, structure, "
        "tone, and argumentative direction."
    ),
    context=[curation_task],
    agent=editor,
)



# create essay  writing task
writing_task = Task(
    description=(
        "Write Draft 1 of the essay focusing on " + essay_topic + "."
        "Make sure to follow the editorial blueprint and incorporate the curated sources effectively."
    ),
    expected_output=(
        "A complete essay draft in markdown."
    ),
    context=[editorial_task],
    agent=writer,
)


# create revision task
revision_task = Task(
    description=(
        "Review the essay draft and provide revision notes."
    ),
    expected_output=(
        "Detailed editorial revision notes."
    ),
    context=[writing_task],
    inputs={
        "previous_draft": writing_task,
        "editorial_plan": editorial_task,
    },
    agent=editor,
)


# create final rewrite task
final_rewrite_task = Task(
    description=(
        "Rewrite the essay according to the revision notes."
    ),
    expected_output=(
        "Final polished essay in markdown format."
    ),
    context=[writing_task, revision_task],
    output_file="outputs/final_essay.md",
    agent=writer,
)



# create research crew and kickoff research phase
logger.info("KICKING OFF RESEARCH PHASE")

research_crew = Crew(
    agents=[web_researcher],
    tasks=[research_task],
    process=Process.sequential,
    verbose=True,
)

research_result = research_crew.kickoff()


# Split the research output into individual sources and save each to a separate file for easier access during curation
research_text = research_result.raw
sources = research_text.split("SOURCE ")

for idx, source in enumerate(sources[1:], start=1):

    filename = f"scraped_sources/source_{idx}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(source)

print("Saved individual source files.")


for filename in os.listdir("scraped_sources"):

    path = os.path.join("scraped_sources", filename)

    with open(path, "r", encoding="utf-8") as f:
        all_sources += f"\n\nFILE: {filename}\n"
        all_sources += f.read()


with open(
    "debug/research_output.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(research_result.raw)

# create curation crew and kickoff curation phase
logger.info("KICKING OFF CURATION PHASE")
curation_crew = Crew(
    agents=[source_curator],
    tasks=[curation_task],
    process=Process.sequential,
    verbose=True,
)

try:
    curation_result = run_with_retry(
    curation_crew,
    inputs={
        "research_materials": all_sources
    }
)
except Exception as e:

    error_text = str(e)

    logger.error(error_text)

    if "429" in error_text:
        logger.error("RATE LIMIT DETECTED")

    if "RESOURCE_EXHAUSTED" in error_text:
        logger.error("GEMINI QUOTA EXHAUSTED")

    raise e


# Save the curation output to a markdown file for easy reference during the editorial phase
with open(
    "curated/curated_sources.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(curation_result.raw)


with open(
    "debug/curation_output.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(curation_result.raw)

# validate that the curation is not empty and has enough content to be useful for the editorial phase
validate_output(curation_result.raw, "CURATION")

logger.info("KICKING OFF EDITORIAL PHASE")
# create editorial crew and kickoff editorial blueprint phase
editorial_crew = Crew(
    agents=[editor],
    tasks=[editorial_task],
    process=Process.sequential,
    verbose=True,
)

editorial_result = editorial_crew.kickoff(
    inputs={
        "curated_sources": curation_result.raw
    }
)


with open(
    "debug/editorial_output.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(editorial_result.raw)

logger.info("KICKING OFF WRITING PHASE")
# step 1 of revision draft process: writer produces first draft based on editorial blueprint
current_draft = ""
revision_notes = ""

writer_crew = Crew(
    agents=[writer],
    tasks=[writing_task],
    process=Process.sequential,
    verbose=True,
)

draft_result = writer_crew.kickoff(
    inputs={
        "editorial_plan": editorial_result.raw,
        "revision_notes": "",
        "previous_draft": "",
    }
)

current_draft = draft_result.raw


for iteration in range(1, 4):

    logger.info(f"STARTING REVISION ROUND {iteration}")

    # EDITOR REVIEW

    revision_task.description = f"""
    Review the following essay draft.

    Draft:
    {current_draft}

    Provide detailed revision notes.
    Focus on:
    - argument quality
    - coherence
    - philosophical depth
    - clarity
    - structure
    - use of the editorial blueprint and curated sources
    """

    review_crew = Crew(
        agents=[editor],
        tasks=[revision_task],
        verbose=True,
    )

    review_result = review_crew.kickoff()

    revision_notes = review_result.raw

    print("\nEDITOR NOTES:\n")
    print(revision_notes)

    # WRITER REVISION

    rewrite_task = Task(
        description=f"""
        Rewrite the essay according to these revision notes:

        {revision_notes}

        Previous draft:

        {current_draft}

        Produce an improved version.
        """,
        expected_output="An improved essay draft.",
        agent=writer,
    )

    rewrite_crew = Crew(
        agents=[writer],
        tasks=[rewrite_task],
        verbose=True,
    )

    rewrite_result = rewrite_crew.kickoff()

    current_draft = rewrite_result.raw


with open("outputs/final_essay.md", "w", encoding="utf-8") as f:
    f.write(current_draft)

print("\nFinal essay saved.")