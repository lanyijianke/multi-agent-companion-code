from sqlalchemy import create_engine, Column, String, Float
from sqlalchemy.orm import declarative_base, sessionmaker

# 初始化数据库连接
# 在生产环境中，这里应该是 MySQL/PostgreSQL 的连接字符串
# 例如: engine = create_engine("postgresql://user:pass@localhost/db")
engine = create_engine("sqlite:///orders.db")
Base = declarative_base()

class Order(Base):
    __tablename__ = "orders"
    
    order_id = Column(String, primary_key=True)
    customer_id = Column(String)  # 【新增】关联用户ID
    status = Column(String)
    item = Column(String)
    price = Column(Float)
    logistics_info = Column(String, nullable=True) # 【新增】物流轨迹或异常信息

class Ticket(Base):
    __tablename__ = "tickets"
    
    ticket_id = Column(String, primary_key=True)
    customer_id = Column(String)
    issue_type = Column(String)
    description = Column(String)
    status = Column(String) # open, resolved, rejected
    created_at = Column(String)
    resolution = Column(String, nullable=True)

# 创建会话工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    """初始化数据库表结构"""
    Base.metadata.create_all(bind=engine)

def get_db():
    """获取数据库会话生成器"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
