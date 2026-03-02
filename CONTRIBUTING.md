# Contributing to Traffic Sign Recognition System

Thank you for your interest in contributing to the Traffic Sign Recognition System! This document provides guidelines and information for contributors.

## 🤝 How to Contribute

### Reporting Issues

- **Bug Reports**: Use [GitHub Issues](https://github.com/your-username/Traffic-Sign-Recognition/issues) with the bug report template
- **Feature Requests**: Use GitHub Issues with the feature request template
- **Questions**: Use [GitHub Discussions](https://github.com/your-username/Traffic-Sign-Recognition/discussions) for questions

### Development Workflow

1. **Fork the Repository**
   ```bash
   git clone https://github.com/your-username/Traffic-Sign-Recognition.git
   cd Traffic-Sign-Recognition
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```

3. **Set Up Development Environment**
   ```bash
   make install-dev
   make setup
   ```

4. **Make Changes**
   - Write code following the style guidelines
   - Add tests for new functionality
   - Update documentation

5. **Run Tests and Quality Checks**
   ```bash
   make dev-test
   ```

6. **Commit Changes**
   ```bash
   git commit -m "feat: add amazing feature"
   ```

7. **Push and Create Pull Request**
   ```bash
   git push origin feature/amazing-feature
   ```

## 📋 Development Guidelines

### Code Style

We use several tools to maintain code quality:

- **Black**: Code formatting
- **isort**: Import sorting
- **flake8**: Linting
- **mypy**: Type checking
- **pre-commit**: Git hooks

#### Formatting Code
```bash
make format
```

#### Running Quality Checks
```bash
make lint
make type-check
```

### Code Structure

```
src/
├── config.py              # Configuration management
├── exceptions.py          # Custom exceptions
├── logger.py              # Logging utilities
├── reproducibility.py     # Reproducibility tools
├── data/                  # Data processing modules
│   ├── validation.py
│   ├── preprocessing.py
│   ├── dataset.py
│   └── augmentation.py
├── models/                # Model implementations
│   ├── custom.py
│   └── transfer.py
├── training.py            # Training pipeline
├── evaluation.py          # Evaluation pipeline
├── metrics.py             # Performance metrics
├── experiment_tracking.py # MLflow integration
└── cli.py                 # Command-line interface
```

### Naming Conventions

- **Files**: `snake_case.py`
- **Classes**: `PascalCase`
- **Functions/Variables**: `snake_case`
- **Constants**: `UPPER_SNAKE_CASE`
- **Private Members**: `_leading_underscore`

### Documentation

- **Docstrings**: Use Google-style docstrings
- **Type Hints**: Required for all public functions
- **Comments**: Explain complex logic, not obvious code

#### Example Docstring
```python
def train_model(model_type: str, epochs: int) -> Dict[str, Any]:
    """Train a traffic sign recognition model.
    
    Args:
        model_type: Type of model to train ('custom_cnn' or 'transfer_learning').
        epochs: Number of training epochs.
        
    Returns:
        Dictionary containing training results and metrics.
        
    Raises:
        TrainingError: If training fails.
        
    Example:
        >>> results = train_model('custom_cnn', 50)
        >>> print(results['accuracy'])
        0.95
    """
```

## 🧪 Testing Guidelines

### Test Structure

```
tests/
├── test_data_validation.py
├── test_models.py
├── test_inference.py
├── test_training.py
└── test_integration.py
```

### Writing Tests

1. **Unit Tests**: Test individual functions and classes
2. **Integration Tests**: Test component interactions
3. **Performance Tests**: Test speed and resource usage
4. **Fixtures**: Use pytest fixtures for setup

#### Example Test
```python
class TestCustomCNN:
    """Test suite for CustomCNN class."""
    
    @pytest.fixture
    def model(self):
        """Create test model instance."""
        return CustomCNN(input_shape=(32, 32, 3), num_classes=10)
    
    def test_model_building(self, model):
        """Test model building."""
        built_model = model.build_model()
        assert built_model is not None
        assert built_model.input_shape == (None, 32, 32, 3)
```

### Running Tests

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run specific test file
pytest tests/test_models.py -v

# Run with markers
pytest tests/ -m "not slow"
```

### Test Coverage

- Aim for 95%+ coverage
- Test edge cases and error conditions
- Mock external dependencies

## 🐳 Docker Development

### Building Images

```bash
# Development image
make docker-build-dev

# Production image
make docker-build

# GPU image
make docker-build-gpu
```

### Running Containers

```bash
# Development environment
make docker-run-dev

# Production environment
make docker-run

# GPU environment
make docker-run-gpu
```

### Container Shell Access

```bash
make docker-shell
```

## 📊 Experiment Tracking

### MLflow Guidelines

1. **Use Descriptive Names**: `experiment_001_custom_cnn_lr001`
2. **Log All Parameters**: Hyperparameters, data splits, random seeds
3. **Log Metrics**: Training/validation metrics, resource usage
4. **Save Artifacts**: Model files, plots, configuration

### Example Experiment Logging
```python
with experiment_tracker.start_run("experiment_001"):
    experiment_tracker.log_params({
        "model_type": "custom_cnn",
        "learning_rate": 0.001,
        "batch_size": 32
    })
    
    experiment_tracker.log_metric("accuracy", 0.95)
    experiment_tracker.log_model(model)
```

## 🔧 Configuration

### Adding New Configuration Options

1. Update `configs/config.yaml`
2. Add corresponding dataclass in `src/config.py`
3. Update validation logic
4. Add tests for new options

#### Example Configuration
```yaml
# configs/config.yaml
new_feature:
  enabled: true
  parameter_1: 42
  parameter_2: "value"
```

```python
# src/config.py
@dataclass
class NewFeatureConfig:
    enabled: bool = True
    parameter_1: int = 42
    parameter_2: str = "value"
```

## 🚀 Deployment

### Development Deployment

```bash
make deploy-staging
```

### Production Deployment

```bash
make deploy-prod
```

### Monitoring

```bash
make deploy-monitoring
```

## 📝 Documentation

### Updating Documentation

1. **README.md**: Update for major features
2. **API Docs**: Update docstrings
3. **Architecture**: Update design documents
4. **Examples**: Add usage examples

### Documentation Style

- Use clear, concise language
- Include code examples
- Add screenshots for UI changes
- Update version information

## 🔍 Code Review Process

### Review Checklist

- [ ] Code follows style guidelines
- [ ] Tests are included and passing
- [ ] Documentation is updated
- [ ] No hardcoded paths or values
- [ ] Error handling is appropriate
- [ ] Performance implications considered
- [ ] Security implications considered

### Review Guidelines

1. **Be Constructive**: Focus on improvement, not criticism
2. **Be Specific**: Reference exact lines and issues
3. **Be Respectful**: Consider different perspectives
4. **Be Thorough**: Check all aspects of the change

## 🏷️ Version Management

### Semantic Versioning

- **Major**: Breaking changes
- **Minor**: New features (backward compatible)
- **Patch**: Bug fixes (backward compatible)

### Release Process

1. Update version in `pyproject.toml`
2. Update `CHANGELOG.md`
3. Create git tag
4. Create GitHub release

## 🐛 Bug Reports

### Bug Report Template

```markdown
**Bug Description**
Brief description of the bug

**Steps to Reproduce**
1. Step 1
2. Step 2
3. Step 3

**Expected Behavior**
What should happen

**Actual Behavior**
What actually happens

**Environment**
- OS: [e.g., Ubuntu 20.04]
- Python: [e.g., 3.9]
- Dependencies: [e.g., TensorFlow 2.15]

**Additional Context**
Any other relevant information
```

## 💡 Feature Requests

### Feature Request Template

```markdown
**Feature Description**
Brief description of the feature

**Problem Statement**
What problem does this solve?

**Proposed Solution**
How should it be implemented?

**Alternatives Considered**
What other approaches were considered?

**Additional Context**
Any other relevant information
```

## 🏆 Recognition

### Contributors

All contributors are recognized in:
- README.md contributors section
- Release notes
- GitHub contributors page

### Types of Contributions

- 💻 Code contributions
- 📝 Documentation
- 🐛 Bug reports
- 💡 Feature requests
- 🎨 Design improvements
- 🌍 Translations
- 📢 Community support

## 📞 Getting Help

### Resources

- **Documentation**: [README.md](README.md)
- **Issues**: [GitHub Issues](https://github.com/your-username/Traffic-Sign-Recognition/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/Traffic-Sign-Recognition/discussions)
- **Wiki**: [Project Wiki](https://github.com/your-username/Traffic-Sign-Recognition/wiki)

### Contact

- **Maintainers**: List in README.md
- **Community**: GitHub Discussions
- **Support**: Create an issue with the "question" label

## 📋 Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment for all contributors.

### Our Standards

- Use welcoming and inclusive language
- Respect different viewpoints and experiences
- Gracefully accept constructive criticism
- Focus on what is best for the community
- Show empathy towards other community members

### Enforcement

Project maintainers have the right and responsibility to remove, edit, or reject comments, commits, code, wiki edits, issues, and other contributions that are not aligned with this Code of Conduct.

## 🚀 Quick Start for Contributors

```bash
# 1. Fork and clone
git clone https://github.com/your-username/Traffic-Sign-Recognition.git
cd Traffic-Sign-Recognition

# 2. Setup development environment
make install-dev
make setup

# 3. Create feature branch
git checkout -b feature/your-feature

# 4. Make changes and test
make dev-test

# 5. Commit and push
git commit -m "feat: add your feature"
git push origin feature/your-feature

# 6. Create pull request
```

Thank you for contributing to the Traffic Sign Recognition System! 🎉
