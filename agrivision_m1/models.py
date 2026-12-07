from datetime import datetime
from sqlalchemy import DateTime,ForeignKey,Integer,String,Text,func
from sqlalchemy.orm import Mapped,mapped_column
from agrivision_m1.database import Base
class Conversation(Base):
 __tablename__="ai_conversations"
 id:Mapped[int]=mapped_column(Integer,primary_key=True)
 title:Mapped[str]=mapped_column(String(200),default="AgriVision conversation")
 created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),server_default=func.now())
class Message(Base):
 __tablename__="ai_messages"
 id:Mapped[int]=mapped_column(Integer,primary_key=True)
 conversation_id:Mapped[int]=mapped_column(ForeignKey("ai_conversations.id",ondelete="CASCADE"),index=True)
 role:Mapped[str]=mapped_column(String(20))
 content:Mapped[str]=mapped_column(Text)
 created_at:Mapped[datetime]=mapped_column(DateTime(timezone=True),server_default=func.now())
