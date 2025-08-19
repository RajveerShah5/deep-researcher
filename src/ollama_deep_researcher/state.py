import operator
from dataclasses import dataclass, field
from typing_extensions import Annotated

@dataclass(kw_only=True)
class reportState:
    research_topic: str = field(default=None) # Report topic     
    search_query: str = field(default=None) # Search query
    web_research_results: Annotated[list, operator.add] = field(default_factory=list) 
    sources_gathered: Annotated[list, operator.add] = field(default_factory=list) 
    research_loop_count: int = field(default=4) # Research loop count
    running_report: str = field(default=None) # Final report

@dataclass(kw_only=True)
class reportStateInput:
    research_topic: str = field(default=None) # Report topic     

@dataclass(kw_only=True)
class reportStateOutput:
    running_report: str = field(default=None) # Final report