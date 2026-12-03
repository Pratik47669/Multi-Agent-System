import re

from agents import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    extract_text,
    invoke_with_provider_fallback,
    writer_chain,
)

def run_research_pipeline(topic:str)->dict:
  state = {}

  #search agent working
  print("\n"  + "=" *50)
  print("step 1 - search agent is  working ...")
  print("="*50)

  def _run_search(provider, model=None):
    search_agent = build_search_agent(provider, model=model)
    return search_agent.invoke(
      {"messages": [("user", f"Find recent, reliable and detailed information about : {topic}. Include full source URLs.")]},
      {"recursion_limit": 12},
    )

  search_result = invoke_with_provider_fallback(_run_search)
  state["search_results"] = extract_text(search_result['messages'][-1])
  print("\n search result",state['search_results'])

  #step 2 - reader agent
  print("\n"  + "=" *50)
  print("step 2 - Reader agent is scraping top resorces ...")
  print("="*50)

  found_urls = list(dict.fromkeys(
    u.rstrip(".,;)]】>\"'") for u in re.findall(r"https?://[^\s\)\]>\"'】]+", state["search_results"])
  ))
  url_block = "\n".join(found_urls[:5]) if found_urls else state["search_results"][:2000]

  def _run_reader(provider, model=None):
    reader_agent = build_reader_agent(provider, model=model)
    return reader_agent.invoke(
      {
        "messages": [(
          "user",
          f"Based on the search about '{topic}', pick the single most relevant URL "
          f"from the list below and call scrape_url once to extract deeper content.\n\n"
          f"Candidate URLs:\n{url_block}",
        )]
      },
      {"recursion_limit": 12},
    )

  reader_result = invoke_with_provider_fallback(_run_reader)
  state['scraped_content'] = extract_text(reader_result['messages'][-1])

  print("\nscraped content\n", state['scraped_content'])

  # step 3 -writer chain
  print("\n"  + "=" *50)
  print("step 3 - Writer is drafting the report ...")
  print("="*50)

  research_combined=(
    f"SEARCH RESULTS : \n {state['search_results']} \n\n"
    f"DEATAILED SCRAPED CONTENT : \n {state['scraped_content']}"
  )

  state["report"] = writer_chain.invoke({
    "topic": topic,
    "research" : research_combined
  })

  print("\n Final Report\n",state['report'])

  #critic report
  print("\n"  + "=" *50)
  print("step 4 - Critic is reviewing the report ...")
  print("="*50)
  
  state["feedback"] = critic_chain.invoke({
    "report":state['report']
  })

  print("\n critic report \n",state['feedback'])

  return state

if __name__ == "__main__":
  topic = input("\n Enter a research topic : ")
  run_research_pipeline(topic)
  