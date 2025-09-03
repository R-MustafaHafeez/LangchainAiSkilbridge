from fastapi import FastAPI, HTTPException, Depends, status, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, EmailStr
from typing import Dict, List, Optional, Any, Union
import uuid
import asyncio
from datetime import datetime, timedelta
import datetime as dt
import logging
from contextlib import asynccontextmanager
import hashlib
import jwt
from passlib.context import CryptContext

# MongoDB imports
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from pymongo.errors import DuplicateKeyError

# LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import Tool
from langchain.agents import create_openai_functions_agent, AgentExecutor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Security
security = HTTPBearer()
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET_KEY = "your-secret-key-here"  # Change in production
ALGORITHM = "HS256"

# MongoDB Models
class PyObjectId(ObjectId):
    @classmethod
    def __get_validators__(cls):
        yield cls.validate

    @classmethod
    def validate(cls, v):
        if not ObjectId.is_valid(v):
            raise ValueError("Invalid ObjectId")
        return ObjectId(v)

    @classmethod
    def __modify_schema__(cls, field_schema):
        field_schema.update(type="string")

# Pydantic Models
class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: str
    company_name: Optional[str] = None

class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    company_name: Optional[str]
    created_at: datetime
    is_active: bool
    subscription_tier: str

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in: int

class ToolConfig(BaseModel):
    name: str
    description: str
    function_code: str  # Python code for the tool function
    parameters: Dict[str, Any]  # JSON schema for parameters

class AgentCreate(BaseModel):
    name: str
    description: str
    model_provider: str = Field(..., description="openai, google, anthropic")
    model_name: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    system_prompt: str
    tools: List[ToolConfig] = []
    memory_window: int = Field(default=10, ge=1, le=50)
    is_public: bool = False

class AgentResponse(BaseModel):
    id: str
    user_id: str
    name: str
    description: str
    model_provider: str
    model_name: str
    temperature: float
    max_tokens: Optional[int]
    system_prompt: str
    tools: List[ToolConfig]
    memory_window: int
    is_public: bool
    created_at: datetime
    updated_at: datetime
    usage_count: int

class AgentUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    model_provider: Optional[str] = None
    model_name: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    system_prompt: Optional[str] = None
    tools: Optional[List[ToolConfig]] = None
    memory_window: Optional[int] = None
    is_public: Optional[bool] = None

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    session_id: str
    agent_id: str
    timestamp: datetime

class AgentSession(BaseModel):
    id: str
    agent_id: str
    user_id: str
    created_at: datetime
    last_activity: datetime
    message_count: int

# Database Manager
class DatabaseManager:
    def __init__(self, mongodb_url: str):
        self.client = AsyncIOMotorClient(mongodb_url)
        self.db = self.client.agent_saas
        self.users = self.db.users
        self.agents = self.db.agents
        self.sessions = self.db.sessions
        self.usage_logs = self.db.usage_logs
    
    async def create_indexes(self):
        """Create database indexes"""
        await self.users.create_index("email", unique=True)
        await self.agents.create_index([("user_id", 1), ("name", 1)])
        await self.sessions.create_index("session_id", unique=True)
        await self.sessions.create_index("user_id")
        await self.usage_logs.create_index([("user_id", 1), ("timestamp", -1)])

# User Management
class UserManager:
    def __init__(self, db: DatabaseManager):
        self.db = db
    
    def hash_password(self, password: str) -> str:
        return pwd_context.hash(password)
    
    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        return pwd_context.verify(plain_password, hashed_password)
    
    def create_access_token(self, data: dict, expires_delta: Optional[timedelta] = None):
        to_encode = data.copy()
        if expires_delta:
            expire = datetime.now(datetime.UTC) + expires_delta
        else:
            expire = datetime.now(datetime.UTC) + timedelta(hours=24)
        
        to_encode.update({"exp": expire})
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt
    
    async def create_user(self, user_data: UserCreate) -> str:
        """Create a new user"""
        user_dict = {
            "email": user_data.email,
            "password_hash": self.hash_password(user_data.password),
            "full_name": user_data.full_name,
            "company_name": user_data.company_name,
            "created_at": datetime.now(dt.UTC),
            "is_active": True,
            "subscription_tier": "free",
            "api_calls_used": 0,
            "api_calls_limit": 1000
        }
        
        try:
            result = await self.db.users.insert_one(user_dict)
            return str(result.inserted_id)
        except DuplicateKeyError:
            raise HTTPException(
                status_code=400,
                detail="User with this email already exists"
            )
    
    async def authenticate_user(self, email: str, password: str) -> Optional[dict]:
        """Authenticate user and return user data"""
        user = await self.db.users.find_one({"email": email})
        if not user or not self.verify_password(password, user["password_hash"]):
            return None
        
        user["id"] = str(user["_id"])
        return user
    
    async def get_user_by_id(self, user_id: str) -> Optional[dict]:
        """Get user by ID"""
        user = await self.db.users.find_one({"_id": ObjectId(user_id)})
        if user:
            user["id"] = str(user["_id"])
        return user

# Agent Management
class AgentManager:
    def __init__(self, db: DatabaseManager):
        self.db = db
        self.sessions: Dict[str, Dict] = {}
        self.session_timeout = timedelta(hours=2)
    
    def _get_llm(self, provider: str, model_name: str, temperature: float, 
                 max_tokens: Optional[int] = None, api_keys: Dict[str, str] = None) -> Any:
        """Get LLM instance based on provider"""
        if api_keys is None:
            api_keys = {}
        
        # Debug print to check provider value
        logger.info(f"Creating LLM with provider: '{provider}', model: '{model_name}'")
        
        if provider.lower() == "openai":
            return ChatOpenAI(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_keys.get("openai", "your-openai-key")
            )
        elif provider.lower() == "google":
            return ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                max_output_tokens=max_tokens,
                google_api_key=api_keys.get("google", "your-google-key")
            )
        elif provider.lower() == "anthropic":
            return ChatAnthropic(
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=api_keys.get("anthropic", "your-anthropic-key")
            )
        else:
            raise ValueError(f"Unsupported provider: '{provider}'. Supported: openai, google, anthropic")
    
    def _create_tools_from_config(self, tool_configs: List[ToolConfig]) -> List[Tool]:
        """Create LangChain tools from configuration"""
        tools = []
        
        for config in tool_configs:
            # Create a safe execution environment for user-defined functions
            try:
                # Basic safety check - in production, use more robust sandboxing
                if any(keyword in config.function_code.lower() for keyword in 
                       ['import os', 'import sys', '__import__', 'exec', 'eval', 'open(']):
                    logger.warning(f"Potentially unsafe code in tool {config.name}")
                    continue
                
                # Create function from code
                local_vars = {}
                exec(config.function_code, {"__builtins__": {}}, local_vars)
                
                # Get the function (assume it's the first function defined)
                func = None
                for var in local_vars.values():
                    if callable(var):
                        func = var
                        break
                
                if func:
                    tool = Tool(
                        name=config.name,
                        description=config.description,
                        func=func
                    )
                    tools.append(tool)
                
            except Exception as e:
                logger.error(f"Error creating tool {config.name}: {e}")
                continue
        
        return tools
    
    async def create_agent(self, user_id: str, agent_data: AgentCreate) -> str:
        """Create a new agent"""
        agent_dict = {
            "user_id": user_id,
            "name": agent_data.name,
            "description": agent_data.description,
            "model_provider": agent_data.model_provider,
            "model_name": agent_data.model_name,
            "temperature": agent_data.temperature,
            "max_tokens": agent_data.max_tokens,
            "system_prompt": agent_data.system_prompt,
            "tools": [tool.dict() for tool in agent_data.tools],
            "memory_window": agent_data.memory_window,
            "is_public": agent_data.is_public,
            "created_at": datetime.now(datetime.UTC),
            "updated_at": datetime.now(datetime.UTC),
            "usage_count": 0
        }
        
        result = await self.db.agents.insert_one(agent_dict)
        return str(result.inserted_id)
    
    async def get_agent(self, agent_id: str, user_id: str) -> Optional[dict]:
        """Get agent by ID"""
        agent = await self.db.agents.find_one({
            "_id": ObjectId(agent_id),
            "$or": [{"user_id": user_id}, {"is_public": True}]
        })
        
        if agent:
            agent["id"] = str(agent["_id"])
        return agent
    
    async def update_agent(self, agent_id: str, user_id: str, update_data: AgentUpdate) -> bool:
        """Update an agent"""
        update_dict = {k: v for k, v in update_data.dict(exclude_unset=True).items() if v is not None}
        if update_dict:
            update_dict["updated_at"] = datetime.now(dt.UTC)
            
            result = await self.db.agents.update_one(
                {"_id": ObjectId(agent_id), "user_id": user_id},
                {"$set": update_dict}
            )
            return result.modified_count > 0
        return False
    
    async def delete_agent(self, agent_id: str, user_id: str) -> bool:
        """Delete an agent"""
        result = await self.db.agents.delete_one({
            "_id": ObjectId(agent_id),
            "user_id": user_id
        })
        return result.deleted_count > 0
    
    async def list_user_agents(self, user_id: str) -> List[dict]:
        """List all agents for a user"""
        cursor = self.db.agents.find({"user_id": user_id})
        agents = []
        
        async for agent in cursor:
            agent["id"] = str(agent["_id"])
            agents.append(agent)
        
        return agents
    
    async def list_public_agents(self, limit: int = 50) -> List[dict]:
        """List public agents"""
        cursor = self.db.agents.find({"is_public": True}).limit(limit)
        agents = []
        
        async for agent in cursor:
            agent["id"] = str(agent["_id"])
            agents.append(agent)
        
        return agents
    
    async def chat_with_agent(self, agent_id: str, user_id: str, message: str, 
                             session_id: Optional[str] = None) -> dict:
        """Chat with an agent"""
        
        # Get agent configuration
        agent = await self.get_agent(agent_id, user_id)
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        # Create or get session
        if session_id is None:
            session_id = str(uuid.uuid4())
        
        if session_id not in self.sessions:
            # Use new LangChain message history instead of deprecated memory
            message_history = InMemoryChatMessageHistory()
            
            self.sessions[session_id] = {
                "agent_id": agent_id,
                "user_id": user_id,
                "message_history": message_history,
                "created_at": datetime.now(dt.UTC),
                "last_activity": datetime.now(dt.UTC),
                "message_count": 0,
                "memory_window": agent["memory_window"]
            }
        
        session = self.sessions[session_id]
        message_history = session["message_history"]
        
        try:
            # Get LLM
            llm = self._get_llm(
                provider=agent["model_provider"],
                model_name=agent["model_name"],
                temperature=agent["temperature"],
                max_tokens=agent["max_tokens"]
            )
            
            # Create tools
            tools = self._create_tools_from_config([
                ToolConfig(**tool) for tool in agent["tools"]
            ])
            
            # Create prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", agent["system_prompt"]),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
            
            # Create agent
            if tools:
                agent_obj = create_openai_functions_agent(llm, tools, prompt)
                agent_executor = AgentExecutor(agent=agent_obj, tools=tools, verbose=True)
                
                # Get response
                response = await agent_executor.ainvoke({
                    "input": message,
                    "chat_history": memory.chat_memory.messages
                })
                
                ai_response = response["output"]
            else:
                # Simple chain without tools
                chain = (
                    RunnablePassthrough.assign(
                        chat_history=lambda x: memory.chat_memory.messages
                    )
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                ai_response = await chain.ainvoke({
                    "input": message,
                    "chat_history": memory.chat_memory.messages
                })
            
            # Update memory
            memory.chat_memory.add_user_message(message)
            memory.chat_memory.add_ai_message(ai_response)
            
            # Update session
            session["last_activity"] = datetime.utcnow()
            session["message_count"] += 1
            
            # Update agent usage count
            await self.db.agents.update_one(
                {"_id": ObjectId(agent_id)},
                {"$inc": {"usage_count": 1}}
            )
            
            # Log usage
            await self.db.usage_logs.insert_one({
                "user_id": user_id,
                "agent_id": agent_id,
                "session_id": session_id,
                "timestamp": datetime.now(dt.UTC),
                "tokens_used": len(message.split()) + len(ai_response.split()),  # Rough estimate
                "cost": 0.0  # Calculate based on model pricing
            })
            
            return {
                "response": ai_response,
                "session_id": session_id,
                "agent_id": agent_id,
                "timestamp": datetime.now(dt.UTC)
            }
            
        except Exception as e:
            logger.error(f"Error in chat: {e}")
            raise HTTPException(status_code=500, detail=f"Error processing message: {str(e)}")

# Global managers
db_manager: Optional[DatabaseManager] = None
user_manager: Optional[UserManager] = None
agent_manager: Optional[AgentManager] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global db_manager, user_manager, agent_manager
    
    # Initialize database
    MONGODB_URL = "mongodb+srv://nicesami156:sami@sami-teesney.4wawt3r.mongodb.net/"  # Change for production
    db_manager = DatabaseManager(MONGODB_URL)
    await db_manager.create_indexes()
    
    # Initialize managers
    user_manager = UserManager(db_manager)
    agent_manager = AgentManager(db_manager)
    
    logger.info("Application started successfully")
    
    yield
    
    # Shutdown
    if db_manager:
        db_manager.client.close()

# Create FastAPI app
app = FastAPI(
    title="AI Agent Creator SaaS",
    description="Create and manage AI agents with custom tools and configurations",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Authentication dependency
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials"
            )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials"
        )
    
    user = await user_manager.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found"
        )
    
    return user

# Auth Routes
@app.post("/auth/register", response_model=dict)
async def register(user_data: UserCreate):
    """Register a new user"""
    user_id = await user_manager.create_user(user_data)
    return {"message": "User created successfully", "user_id": user_id}

@app.post("/auth/login", response_model=TokenResponse)
async def login(login_data: LoginRequest):
    """Login user"""
    user = await user_manager.authenticate_user(login_data.email, login_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password"
        )
    
    access_token_expires = timedelta(hours=24)
    access_token = user_manager.create_access_token(
        data={"sub": user["id"]}, expires_delta=access_token_expires
    )
    
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=86400  # 24 hours in seconds
    )

# User Routes
@app.get("/users/me", response_model=UserResponse)
async def get_current_user_info(current_user: dict = Depends(get_current_user)):
    """Get current user information"""
    return UserResponse(
        id=current_user["id"],
        email=current_user["email"],
        full_name=current_user["full_name"],
        company_name=current_user.get("company_name"),
        created_at=current_user["created_at"],
        is_active=current_user["is_active"],
        subscription_tier=current_user["subscription_tier"]
    )

# Agent Routes
@app.post("/agents", response_model=dict)
async def create_agent(
    agent_data: AgentCreate,
    current_user: dict = Depends(get_current_user)
):
    """Create a new agent"""
    agent_id = await agent_manager.create_agent(current_user["id"], agent_data)
    return {"message": "Agent created successfully", "agent_id": agent_id}

@app.get("/agents/me", response_model=List[AgentResponse])
async def list_my_agents(current_user: dict = Depends(get_current_user)):
    """List user's agents"""
    agents = await agent_manager.list_user_agents(current_user["id"])
    return [AgentResponse(**agent) for agent in agents]

@app.get("/agents/public", response_model=List[AgentResponse])
async def list_public_agents():
    """List public agents"""
    agents = await agent_manager.list_public_agents()
    return [AgentResponse(**agent) for agent in agents]

@app.get("/agents/{agent_id}", response_model=AgentResponse)
async def get_agent(
    agent_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Get agent details"""
    agent = await agent_manager.get_agent(agent_id, current_user["id"])
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    return AgentResponse(**agent)

@app.put("/agents/{agent_id}")
async def update_agent(
    agent_id: str,
    update_data: AgentUpdate,
    current_user: dict = Depends(get_current_user)
):
    """Update an agent"""
    updated = await agent_manager.update_agent(agent_id, current_user["id"], update_data)
    if not updated:
        raise HTTPException(status_code=404, detail="Agent not found or no changes made")
    
    return {"message": "Agent updated successfully"}

@app.delete("/agents/{agent_id}")
async def delete_agent(
    agent_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Delete an agent"""
    deleted = await agent_manager.delete_agent(agent_id, current_user["id"])
    if not deleted:
        raise HTTPException(status_code=404, detail="Agent not found")
    
    return {"message": "Agent deleted successfully"}

# Chat Routes
@app.post("/agents/{agent_id}/chat", response_model=ChatResponse)
async def chat_with_agent(
    agent_id: str,
    chat_request: ChatRequest,
    current_user: dict = Depends(get_current_user)
):
    """Chat with an agent"""
    result = await agent_manager.chat_with_agent(
        agent_id=agent_id,
        user_id=current_user["id"],
        message=chat_request.message,
        session_id=chat_request.session_id
    )
    
    return ChatResponse(**result)

# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
                            "timestamp": datetime.now(dt.UTC),
        "version": "1.0.0"
    }

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "AI Agent Creator SaaS API",
        "version": "1.0.0",
        "docs": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)