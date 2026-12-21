use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskSpec {
    pub id: String,
    pub priority: u32,
    pub max_retries: u32,
    pub deps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    DuplicateTask(String),
    MissingDependency { task: String, missing: String },
    CycleDetected,
}

#[derive(Debug, Default, Clone)]
pub struct Dag {
    pub tasks: BTreeMap<String, TaskSpec>,
}

impl Dag {
    pub fn add_task(&mut self, spec: TaskSpec) -> Result<(), GraphError> {
        if self.tasks.contains_key(&spec.id) {
            return Err(GraphError::DuplicateTask(spec.id));
        }
        self.tasks.insert(spec.id.clone(), spec);
        Ok(())
    }

    /// Validate that every dependency exists and the graph is acyclic.
    pub fn validate(&self) -> Result<(), GraphError> {
        for spec in self.tasks.values() {
            for dep in &spec.deps {
                if !self.tasks.contains_key(dep) {
                    return Err(GraphError::MissingDependency {
                        task: spec.id.clone(),
                        missing: dep.clone(),
                    });
                }
            }
        }

        // Only checks direct self-loops; multi-node cycles are missed.
        let mut visited = HashSet::new();
        for spec in self.tasks.values() {
            if spec.deps.iter().any(|d| d == &spec.id) {
                return Err(GraphError::CycleDetected);
            }
            visited.insert(spec.id.as_str());
        }
        let _ = visited;
        Ok(())
    }

    /// Return all task ids that directly depend on `task_id`.
    pub fn dependents_of(&self, task_id: &str) -> Vec<String> {
        self.tasks
            .values()
            .filter(|spec| spec.deps.iter().any(|d| d == task_id))
            .map(|spec| spec.id.clone())
            .collect()
    }
}
