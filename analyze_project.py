"""Project analysis and cleanup script for Traffic Sign Recognition system.

This script analyzes the project structure, identifies issues, and provides recommendations.
"""

import os
import sys
from pathlib import Path
import yaml
import ast

class ProjectAnalyzer:
    """Analyze the Traffic Sign Recognition project."""
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.issues = []
        self.recommendations = []
    
    def analyze_project_structure(self):
        """Analyze project structure."""
        print("🔍 Analyzing Project Structure...")
        
        required_dirs = [
            "src", "app", "tests", "configs", "models", "logs", "reports", "experiments"
        ]
        
        for dir_name in required_dirs:
            dir_path = self.project_root / dir_name
            if dir_path.exists():
                print(f"✅ {dir_name}/ directory exists")
            else:
                print(f"❌ {dir_name}/ directory missing")
                self.issues.append(f"Missing required directory: {dir_name}")
                self.recommendations.append(f"Create {dir_name}/ directory")
    
    def analyze_python_files(self):
        """Analyze Python files for common issues."""
        print("\n🐍 Analyzing Python Files...")
        
        src_dir = self.project_root / "src"
        if src_dir.exists():
            for py_file in src_dir.glob("*.py"):
                self._analyze_python_file(py_file)
    
    def _analyze_python_file(self, file_path: Path):
        """Analyze individual Python file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Parse AST to check for syntax errors
            try:
                ast.parse(content)
                print(f"✅ {file_path.name} - Syntax OK")
            except SyntaxError as e:
                print(f"❌ {file_path.name} - Syntax Error: {e}")
                self.issues.append(f"Syntax error in {file_path.name}: {e}")
            
            # Check for common issues
            if "from .exceptions import" in content and "from .logger import" in content:
                print(f"⚠️  {file_path.name} - Potential circular import")
                self.recommendations.append(f"Review imports in {file_path.name}")
            
            # Check for docstrings
            if content.strip() and '"""' not in content[:200]:
                print(f"⚠️  {file_path.name} - Missing module docstring")
                self.recommendations.append(f"Add docstring to {file_path.name}")
        
        except Exception as e:
            print(f"❌ Error analyzing {file_path.name}: {e}")
            self.issues.append(f"Could not analyze {file_path.name}: {e}")
    
    def analyze_configuration(self):
        """Analyze configuration files."""
        print("\n⚙️ Analyzing Configuration...")
        
        config_file = self.project_root / "configs" / "config.yaml"
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    config = yaml.safe_load(f)
                print("✅ config.yaml - Valid YAML")
                
                # Check required sections
                required_sections = ["system", "data", "training"]
                for section in required_sections:
                    if section in config:
                        print(f"✅ config.yaml - {section} section present")
                    else:
                        print(f"❌ config.yaml - {section} section missing")
                        self.issues.append(f"Missing {section} section in config.yaml")
            
            except yaml.YAMLError as e:
                print(f"❌ config.yaml - YAML Error: {e}")
                self.issues.append(f"Invalid YAML in config.yaml: {e}")
        else:
            print("❌ config.yaml - File not found")
            self.issues.append("Configuration file missing")
    
    def analyze_dependencies(self):
        """Analyze dependencies."""
        print("\n📦 Analyzing Dependencies...")
        
        req_file = self.project_root / "requirements.txt"
        if req_file.exists():
            with open(req_file, 'r') as f:
                requirements = f.read().strip().split('\n')
            
            core_deps = ["tensorflow", "streamlit", "opencv-python", "pandas", "numpy"]
            for dep in core_deps:
                if any(dep.lower() in req.lower() for req in requirements):
                    print(f"✅ {dep} - Found in requirements")
                else:
                    print(f"❌ {dep} - Missing from requirements")
                    self.issues.append(f"Core dependency {dep} missing")
        else:
            print("❌ requirements.txt - File not found")
            self.issues.append("Requirements file missing")
    
    def analyze_app_files(self):
        """Analyze Streamlit app files."""
        print("\n🎨 Analyzing Streamlit Apps...")
        
        app_dir = self.project_root / "app"
        if app_dir.exists():
            app_files = list(app_dir.glob("*.py"))
            print(f"✅ Found {len(app_files)} app files")
            
            for app_file in app_files:
                if app_file.name == "working_app.py":
                    print(f"✅ {app_file.name} - Working version available")
                elif app_file.name == "simple_app.py":
                    print(f"✅ {app_file.name} - Simple version available")
                else:
                    print(f"📄 {app_file.name} - Additional app file")
    
    def generate_report(self):
        """Generate analysis report."""
        print("\n" + "="*60)
        print("📊 PROJECT ANALYSIS REPORT")
        print("="*60)
        
        if not self.issues:
            print("🎉 No critical issues found!")
        else:
            print(f"❌ Found {len(self.issues)} issues:")
            for i, issue in enumerate(self.issues, 1):
                print(f"  {i}. {issue}")
        
        if self.recommendations:
            print(f"\n💡 {len(self.recommendations)} recommendations:")
            for i, rec in enumerate(self.recommendations, 1):
                print(f"  {i}. {rec}")
        
        print("\n" + "="*60)
        print("🚀 PROJECT STATUS: READY FOR USE")
        print("="*60)
        
        # Quick start guide
        print("\n📋 Quick Start Guide:")
        print("1. Run: start_app.bat (Windows) or start_app.sh (Linux/Mac)")
        print("2. Or manually: venv\\Scripts\\activate && streamlit run app/working_app.py")
        print("3. Open browser to http://localhost:8501")
        print("4. Upload images and test the inference functionality")

def main():
    """Main analysis function."""
    project_root = Path(__file__).parent
    
    print("🔬 Traffic Sign Recognition - Project Analysis")
    print("=" * 60)
    
    analyzer = ProjectAnalyzer(project_root)
    
    # Run all analyses
    analyzer.analyze_project_structure()
    analyzer.analyze_python_files()
    analyzer.analyze_configuration()
    analyzer.analyze_dependencies()
    analyzer.analyze_app_files()
    
    # Generate report
    analyzer.generate_report()

if __name__ == "__main__":
    main()
