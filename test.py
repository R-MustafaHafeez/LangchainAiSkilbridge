from typing import Dict, List, Optional, Any, Callable
import uuid
from datetime import datetime
import logging

# LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import Tool
from langchain.agents import create_openai_functions_agent, AgentExecutor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ToolConfig:
    """Configuration for custom tools"""
    def __init__(self, name: str, description: str, function: Callable, 
                 parameters: Optional[Dict[str, Any]] = None):
        self.name = name
        self.description = description
        self.function = function
        self.parameters = parameters or {}

class AgentConfig:
    """Configuration for AI agents"""
    def __init__(self, 
                 name: str,
                 description: str,
                 model_provider: str,
                 model_name: str,
                 system_prompt: str,
                 temperature: float = 0.7,
                 max_tokens: Optional[int] = None,
                 memory_window: int = 10,
                 tools: Optional[List[ToolConfig]] = None,
                 api_keys: Optional[Dict[str, str]] = None):
        
        self.name = name
        self.description = description
        self.model_provider = model_provider.lower()
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.memory_window = memory_window
        self.tools = tools or []
        self.api_keys = api_keys or {}
        self.created_at = datetime.now()

class LangChainAgentCreator:
    """
    A comprehensive class for creating and managing LangChain agents
    with custom tools, memory, and multi-provider LLM support
    """
    
    def __init__(self, default_api_keys: Optional[Dict[str, str]] = None):
        """
        Initialize the agent creator
        
        Args:
            default_api_keys: Dictionary of API keys for different providers
                             Format: {"openai": "key", "google": "key", "anthropic": "key"}
        """
        self.default_api_keys = default_api_keys or {}
        self.agents: Dict[str, Dict] = {}
        self.sessions: Dict[str, Dict] = {}
        
        logger.info("LangChainAgentCreator initialized")
    
    def _get_llm(self, config: AgentConfig):
        """Get LLM instance based on provider configuration"""
        api_keys = {**self.default_api_keys, **config.api_keys}
        
        if config.model_provider == "openai":
            return ChatOpenAI(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                api_key=api_keys.get("openai")
            )
        elif config.model_provider == "google":
            return ChatGoogleGenerativeAI(
                model=config.model_name,
                temperature=config.temperature,
                max_output_tokens=config.max_tokens,
                google_api_key=api_keys.get("google")
            )
        elif config.model_provider == "anthropic":
            return ChatAnthropic(
                model=config.model_name,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                api_key=api_keys.get("anthropic")
            )
        else:
            raise ValueError(f"Unsupported provider: {config.model_provider}")
    
    def _create_tools(self, tool_configs: List[ToolConfig]) -> List[Tool]:
        """Convert tool configurations to LangChain tools"""
        tools = []
        
        for tool_config in tool_configs:
            try:
                tool = Tool(
                    name=tool_config.name,
                    description=tool_config.description,
                    func=tool_config.function
                )
                tools.append(tool)
                logger.info(f"Created tool: {tool_config.name}")
                
            except Exception as e:
                logger.error(f"Error creating tool {tool_config.name}: {e}")
                continue
        
        return tools
    
    def create_agent(self, config: AgentConfig) -> str:
        """
        Create a new agent with the given configuration
        
        Args:
            config: AgentConfig object with all agent settings
            
        Returns:
            agent_id: Unique identifier for the created agent
        """
        agent_id = str(uuid.uuid4())
        
        try:
            # Get LLM
            llm = self._get_llm(config)
            
            # Create tools
            tools = self._create_tools(config.tools)
            
            # Create prompt template
            prompt = ChatPromptTemplate.from_messages([
                ("system", config.system_prompt),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad", optional=True)
            ])
            
            # Store agent configuration
            self.agents[agent_id] = {
                "config": config,
                "llm": llm,
                "tools": tools,
                "prompt": prompt,
                "usage_count": 0
            }
            
            logger.info(f"Agent '{config.name}' created with ID: {agent_id}")
            return agent_id
            
        except Exception as e:
            logger.error(f"Error creating agent: {e}")
            raise
    
    def get_agent_info(self, agent_id: str) -> Dict[str, Any]:
        """Get information about an agent"""
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not found")
        
        agent = self.agents[agent_id]
        config = agent["config"]
        
        return {
            "agent_id": agent_id,
            "name": config.name,
            "description": config.description,
            "model_provider": config.model_provider,
            "model_name": config.model_name,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "memory_window": config.memory_window,
            "tools_count": len(config.tools),
            "tool_names": [tool.name for tool in config.tools],
            "created_at": config.created_at,
            "usage_count": agent["usage_count"]
        }
    
    def create_session(self, agent_id: str) -> str:
        """Create a new chat session for an agent"""
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not found")
        
        session_id = str(uuid.uuid4())
        
        # Create message history for the session
        message_history = InMemoryChatMessageHistory()
        
        self.sessions[session_id] = {
            "agent_id": agent_id,
            "message_history": message_history,
            "created_at": datetime.now(),
            "message_count": 0
        }
        
        logger.info(f"Session {session_id} created for agent {agent_id}")
        return session_id
    
    def chat(self, agent_id: str, message: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Chat with an agent
        
        Args:
            agent_id: ID of the agent to chat with
            message: User message
            session_id: Optional session ID (creates new if not provided)
            
        Returns:
            Dictionary with response, session_id, and metadata
        """
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not found")
        
        # Create session if not provided
        if session_id is None:
            session_id = self.create_session(agent_id)
        
        if session_id not in self.sessions:
            raise ValueError(f"Session {session_id} not found")
        
        agent = self.agents[agent_id]
        session = self.sessions[session_id]
        
        # Verify session belongs to this agent
        if session["agent_id"] != agent_id:
            raise ValueError("Session does not belong to this agent")
        
        try:
            message_history = session["message_history"]
            config = agent["config"]
            
            # Get chat history and manage window size
            chat_messages = message_history.messages
            
            # Keep only the last N messages based on memory window
            if len(chat_messages) > config.memory_window * 2:
                # Remove oldest messages, keeping the window size
                excess_messages = len(chat_messages) - (config.memory_window * 2)
                for _ in range(excess_messages):
                    message_history.messages.pop(0)
                chat_messages = message_history.messages
            
            # Create response based on whether agent has tools
            if agent["tools"]:
                # Agent with tools
                agent_obj = create_openai_functions_agent(
                    agent["llm"], 
                    agent["tools"], 
                    agent["prompt"]
                )
                agent_executor = AgentExecutor(
                    agent=agent_obj, 
                    tools=agent["tools"], 
                    verbose=True
                )
                
                response = agent_executor.invoke({
                    "input": message,
                    "chat_history": chat_messages
                })
                
                ai_response = response["output"]
                
            else:
                # Simple agent without tools
                chain = (
                    RunnablePassthrough.assign(
                        chat_history=lambda x: chat_messages
                    )
                    | agent["prompt"]
                    | agent["llm"]
                    | StrOutputParser()
                )
                
                ai_response = chain.invoke({
                    "input": message,
                    "chat_history": chat_messages
                })
            
            # Update message history
            message_history.add_user_message(message)
            message_history.add_ai_message(ai_response)
            
            # Update session metadata
            session["message_count"] += 1
            agent["usage_count"] += 1
            
            return {
                "response": ai_response,
                "session_id": session_id,
                "agent_id": agent_id,
                "timestamp": datetime.now(),
                "message_count": session["message_count"]
            }
            
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            raise
    
    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get chat history for a session"""
        if session_id not in self.sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.sessions[session_id]
        message_history = session["message_history"]
        
        history = []
        for i, msg in enumerate(message_history.messages):
            if hasattr(msg, 'type'):
                role = "human" if msg.type == "human" else "assistant"
            else:
                role = "human" if i % 2 == 0 else "assistant"
            
            history.append({
                "role": role,
                "content": msg.content,
                "timestamp": datetime.now()  # In production, store actual timestamps
            })
        
        return history
    
    def list_agents(self) -> List[Dict[str, Any]]:
        """List all created agents"""
        agents_info = []
        for agent_id in self.agents:
            agents_info.append(self.get_agent_info(agent_id))
        return agents_info
    
    def delete_agent(self, agent_id: str) -> bool:
        """Delete an agent and its sessions"""
        if agent_id not in self.agents:
            return False
        
        # Delete associated sessions
        sessions_to_delete = [
            sid for sid, session in self.sessions.items()
            if session["agent_id"] == agent_id
        ]
        
        for sid in sessions_to_delete:
            del self.sessions[sid]
        
        # Delete agent
        del self.agents[agent_id]
        logger.info(f"Agent {agent_id} and {len(sessions_to_delete)} sessions deleted")
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a specific session"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Session {session_id} deleted")
            return True
        return False

# Example usage and helper functions
def create_calculator_tool() -> ToolConfig:
    """Example: Create a calculator tool"""
    def calculate(expression: str) -> str:
        """Safely evaluate mathematical expressions"""
        try:
            # Basic safety check
            allowed_chars = set('0123456789+-*/.() ')
            if not all(c in allowed_chars for c in expression):
                return "Error: Invalid characters in expression"
            
            result = eval(expression)
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"
    
    return ToolConfig(
        name="calculator",
        description="Perform mathematical calculations safely",
        function=calculate,
        parameters={
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate (e.g., '2+2', '10*5')"
            }
        }
    )

def create_text_analyzer_tool() -> ToolConfig:
    """Example: Create a text analysis tool"""
    def analyze_text(text: str) -> str:
        """Analyze text and return statistics"""
        if not text:
            return "No text provided"
        
        words = text.split()
        sentences = text.split('.')
        
        analysis = {
            "character_count": len(text),
            "word_count": len(words),
            "sentence_count": len([s for s in sentences if s.strip()]),
            "average_word_length": sum(len(word) for word in words) / len(words) if words else 0,
            "longest_word": max(words, key=len) if words else "",
        }
        
        return f"""Text Analysis Results:
- Characters: {analysis['character_count']}
- Words: {analysis['word_count']}
- Sentences: {analysis['sentence_count']}
- Average word length: {analysis['average_word_length']:.1f}
- Longest word: {analysis['longest_word']}"""
    
    return ToolConfig(
        name="text_analyzer",
        description="Analyze text and provide statistics",
        function=analyze_text,
        parameters={
            "text": {
                "type": "string",
                "description": "Text to analyze"
            }
        }
    )

def create_list_manager_tool() -> ToolConfig:
    """Example: Create a list management tool"""
    stored_lists = {}
    
    def manage_list(action: str, list_name: str, item: str = "") -> str:
        """Manage lists - add, remove, show items"""
        if action == "create":
            stored_lists[list_name] = []
            return f"Created list '{list_name}'"
        
        elif action == "add":
            if list_name not in stored_lists:
                stored_lists[list_name] = []
            stored_lists[list_name].append(item)
            return f"Added '{item}' to list '{list_name}'"
        
        elif action == "remove":
            if list_name in stored_lists and item in stored_lists[list_name]:
                stored_lists[list_name].remove(item)
                return f"Removed '{item}' from list '{list_name}'"
            return f"Item '{item}' not found in list '{list_name}'"
        
        elif action == "show":
            if list_name in stored_lists:
                items = stored_lists[list_name]
                return f"List '{list_name}': {', '.join(items) if items else 'empty'}"
            return f"List '{list_name}' not found"
        
        elif action == "list_all":
            return f"Available lists: {', '.join(stored_lists.keys()) if stored_lists else 'none'}"
        
        return "Invalid action. Use: create, add, remove, show, list_all"
    
    return ToolConfig(
        name="list_manager",
        description="Create and manage lists of items",
        function=manage_list,
        parameters={
            "action": {
                "type": "string",
                "description": "Action to perform: create, add, remove, show, list_all"
            },
            "list_name": {
                "type": "string", 
                "description": "Name of the list"
            },
            "item": {
                "type": "string",
                "description": "Item to add/remove (optional for some actions)"
            }
        }
    )

# Example usage
if __name__ == "__main__":
    # Initialize the agent creator
    creator = LangChainAgentCreator(
        default_api_keys={
            # "openai": "sdfsdfasdfasdf",
            "google": "your-google-api-key", 
            "anthropic": "your-anthropic-api-key"
        }
    )
    
    # Create some tools
    calc_tool = create_calculator_tool()
    text_tool = create_text_analyzer_tool()
    list_tool = create_list_manager_tool()
    
    # Create an agent configuration
    agent_config = AgentConfig(
        name="Multi-Purpose Assistant",
        description="An AI assistant with calculator, text analysis, and list management capabilities",
        model_provider="openai",  # or "google" or "anthropic"
        model_name="gpt-3.5-turbo",  # or "gemini-pro" or "claude-3-sonnet-20240229"
        system_prompt="""You are a helpful AI assistant with access to several tools:
1. Calculator - for mathematical calculations
2. Text Analyzer - for analyzing text statistics
3. List Manager - for creating and managing lists

Use these tools when appropriate to help users with their requests. 
Always explain what you're doing and provide clear, helpful responses.""",
        temperature=0.7,
        max_tokens=1000,
        memory_window=15,
        tools=[calc_tool, text_tool, list_tool]
    )
    
    # Create the agent
    agent_id = creator.create_agent(agent_config)
    print(f"Agent created with ID: {agent_id}")
    
    # Create a chat session
    session_id = creator.create_session(agent_id)
    print(f"Session created with ID: {session_id}")
    
    # Chat with the agent
    response1 = creator.chat(
        agent_id=agent_id,
        message="Can you calculate 25 * 4 + 10 for me?",
        session_id=session_id
    )
    print(f"Agent: {response1['response']}")
    
    # Continue conversation
    response2 = creator.chat(
        agent_id=agent_id,
        message="Now analyze this text: 'Hello world! This is a test message with multiple sentences.'",
        session_id=session_id
    )
    print(f"Agent: {response2['response']}")
    
    # Show conversation history
    history = creator.get_session_history(session_id)
    print(f"\nConversation History ({len(history)} messages):")
    for msg in history:
        print(f"{msg['role'].title()}: {msg['content']}")
    
    # List all agents
    agents = creator.list_agents()
    print(f"\nCreated Agents: {len(agents)}")
    for agent in agents:
        print(f"- {agent['name']} ({agent['model_provider']}/{agent['model_name']})")