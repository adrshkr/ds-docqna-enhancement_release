from enum import Enum
from typing import Annotated, Literal, Sequence, Dict, Any
from typing_extensions import TypedDict
from typing import List, Optional, Tuple
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class Data_Source_Type(str, Enum):
  TEXT = "UNSTRUCTURED_TEXT"
  TABLE = "STRUCTURED_TABLE"
  TEMP_TABLE = "STRUCTURED_TABLE_TEMPORARY"


class Action_Type(str, Enum):
  QUERY = "query_data"
  ANNOTATE = "annotate_data"
  SUMMARISE = "summarise_answer"
  END = "__end__"


class Action_Details(TypedDict):
  # search_query: str
  instruction: str
  target_data_sources: List[dict]
  args: Optional[List[str]]


class Action(TypedDict):
  action_num: int
  action_type: Action_Type
  action_details: List[Action_Details]


class OutputEntry(TypedDict):
  step_no: int
  planned_action: Optional[str]
  executed_action: Optional[str]
  output: Optional[Dict[str, Any]]
  insight: Optional[str]


class AgentState(TypedDict):
  """
  This represents the state of the agent at any given point, as it proceeds through execution
  """
  client: str
  project_id: int
  model_type: str
  api_key: str
  token_tracker: dict
  db_connection_details: dict
  user_query: str  # query posed by the user
  original_user_sources: List[dict]  # an initial list of file (sources) selected and given by the user
  shortlisted_user_sources: List[dict]
  messages: Annotated[Sequence[BaseMessage], add_messages]
  actions: List[Action]
  max_retries: int
  retries_remaining: int
  current_step_reason: str
  remaining_steps: List[dict]
  chart: dict
  tableData: List[dict]
  insight: str
  confidence: str
  output: List[OutputEntry]

class DBDetails(TypedDict):
  """
  This represents the database connection details
  """
  db_type: str
  host: str
  port: int
  user: str
  password: str
  database: str
  schema: Optional[str] = None
  warehouse: Optional[str] = None
  role: Optional[str] = None


class FileDetails(TypedDict):
  """
  This represents the file details. Each file should be provided in this format.
  """
  id: int
  extid: int
  filename: str
  displayname: str
  tablename: str
  filetype: str
  db_connection_details: Optional[DBDetails] = None