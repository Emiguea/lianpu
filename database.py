import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from config import DB_PATH


class DatabaseManager:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS face_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                role_type TEXT NOT NULL,
                description TEXT,
                main_colors TEXT,
                pattern_type TEXT,
                image_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recognition_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                predicted_role TEXT NOT NULL,
                confidence REAL NOT NULL,
                color_analysis TEXT,
                pattern_analysis TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_role_type ON face_profiles(role_type)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_created_at ON recognition_records(created_at)')
        
        self._init_default_profiles(cursor)
        
        conn.commit()
        conn.close()
    
    def _init_default_profiles(self, cursor):
        default_profiles = [
            ("关羽", "净", "忠义神勇的武将形象，红脸美髯，为武财神象征", "红色", "红脸", None),
            ("包拯", "净", "刚正不阿的清官形象，黑脸额有月牙，象征铁面无私", "黑色", "黑脸", None),
            ("曹操", "净", "奸诈多疑的枭雄形象，整脸涂白，象征奸诈", "白色", "白脸", None),
            ("窦尔敦", "净", "刚直勇猛的绿林好汉形象，蓝脸红须，性格豪爽", "蓝色", "蓝脸", None),
            ("程咬金", "净", "性格直爽的武将形象，绿脸，象征勇猛暴躁", "绿色", "绿脸", None),
            ("典韦", "净", "勇猛善战的武将形象，黄脸，象征凶猛骁勇", "黄色", "黄脸", None),
            ("徐延昭", "净", "忠心耿耿的老臣形象，紫脸，象征肃穆稳重", "紫色", "紫脸", None),
            ("孙悟空", "净", "神通广大的齐天大圣形象，金脸，象征神仙", "金色", "金银脸", None),
        ]
        
        cursor.execute('SELECT COUNT(*) FROM face_profiles')
        if cursor.fetchone()[0] == 0:
            for profile in default_profiles:
                cursor.execute('''
                    INSERT INTO face_profiles (name, role_type, description, main_colors, pattern_type, image_path)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', profile)
    
    def add_face_profile(self, name: str, role_type: str, description: str = "",
                         main_colors: str = "", pattern_type: str = "", 
                         image_path: str = None) -> int:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO face_profiles (name, role_type, description, main_colors, pattern_type, image_path)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (name, role_type, description, main_colors, pattern_type, image_path))
        
        profile_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return profile_id
    
    def get_face_profile(self, profile_id: int) -> Optional[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM face_profiles WHERE id = ?', (profile_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_all_face_profiles(self, role_type: str = None) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        if role_type:
            cursor.execute('SELECT * FROM face_profiles WHERE role_type = ? ORDER BY name', (role_type,))
        else:
            cursor.execute('SELECT * FROM face_profiles ORDER BY name')
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def search_face_profiles(self, keyword: str) -> List[Dict]:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        search_pattern = f'%{keyword}%'
        cursor.execute('''
            SELECT * FROM face_profiles 
            WHERE name LIKE ? OR description LIKE ? OR main_colors LIKE ?
            ORDER BY name
        ''', (search_pattern, search_pattern, search_pattern))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def add_recognition_record(self, image_path: str, predicted_role: str, 
                                confidence: float, color_analysis: Dict = None,
                                pattern_analysis: Dict = None) -> int:
        import json
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        color_analysis_str = json.dumps(color_analysis, ensure_ascii=False) if color_analysis else None
        pattern_analysis_str = json.dumps(pattern_analysis, ensure_ascii=False) if pattern_analysis else None
        
        cursor.execute('''
            INSERT INTO recognition_records 
            (image_path, predicted_role, confidence, color_analysis, pattern_analysis)
            VALUES (?, ?, ?, ?, ?)
        ''', (image_path, predicted_role, confidence, color_analysis_str, pattern_analysis_str))
        
        record_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return record_id
    
    def get_recognition_record(self, record_id: int) -> Optional[Dict]:
        import json
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM recognition_records WHERE id = ?', (record_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            record = dict(row)
            if record['color_analysis']:
                record['color_analysis'] = json.loads(record['color_analysis'])
            if record['pattern_analysis']:
                record['pattern_analysis'] = json.loads(record['pattern_analysis'])
            return record
        return None
    
    def get_all_recognition_records(self, limit: int = 100, 
                                      start_date: str = None, 
                                      end_date: str = None) -> List[Dict]:
        import json
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        query = 'SELECT * FROM recognition_records WHERE 1=1'
        params = []
        
        if start_date:
            query += ' AND date(created_at) >= ?'
            params.append(start_date)
        if end_date:
            query += ' AND date(created_at) <= ?'
            params.append(end_date)
        
        query += ' ORDER BY created_at DESC'
        
        if limit > 0:
            query += f' LIMIT {limit}'
            params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()
        
        records = []
        for row in rows:
            record = dict(row)
            if record['color_analysis']:
                record['color_analysis'] = json.loads(record['color_analysis'])
            if record['pattern_analysis']:
                record['pattern_analysis'] = json.loads(record['pattern_analysis'])
            records.append(record)
        
        return records
    
    def get_recognition_statistics(self) -> Dict:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM recognition_records')
        total_records = cursor.fetchone()[0]
        
        cursor.execute('''
            SELECT predicted_role, COUNT(*) as count 
            FROM recognition_records 
            GROUP BY predicted_role
        ''')
        role_distribution = {row[0]: row[1] for row in cursor.fetchall()}
        
        cursor.execute('''
            SELECT date(created_at) as day, COUNT(*) as count
            FROM recognition_records
            GROUP BY date(created_at)
            ORDER BY day DESC
            LIMIT 7
        ''')
        daily_stats = [{"date": row[0], "count": row[1]} for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "total_records": total_records,
            "role_distribution": role_distribution,
            "daily_stats": daily_stats
        }
    
    def update_face_profile(self, profile_id: int, **kwargs) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        valid_fields = ['name', 'role_type', 'description', 'main_colors', 'pattern_type', 'image_path']
        update_fields = []
        update_values = []
        
        for field, value in kwargs.items():
            if field in valid_fields:
                update_fields.append(f'{field} = ?')
                update_values.append(value)
        
        if not update_fields:
            conn.close()
            return False
        
        update_fields.append('updated_at = CURRENT_TIMESTAMP')
        update_values.append(profile_id)
        
        query = f"UPDATE face_profiles SET {', '.join(update_fields)} WHERE id = ?"
        cursor.execute(query, update_values)
        
        affected = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return affected
    
    def delete_face_profile(self, profile_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM face_profiles WHERE id = ?', (profile_id,))
        affected = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return affected
    
    def delete_recognition_record(self, record_id: int) -> bool:
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM recognition_records WHERE id = ?', (record_id,))
        affected = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return affected


def create_database_manager() -> DatabaseManager:
    return DatabaseManager()
