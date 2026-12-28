use sched_dag::{Dag, GraphError, Scheduler, TaskSpec, TaskState};

fn task(id: &str, priority: u32, max_retries: u32, deps: &[&str]) -> TaskSpec {
    TaskSpec {
        id: id.to_string(),
        priority,
        max_retries,
        deps: deps.iter().map(|d| (*d).to_string()).collect(),
    }
}

#[test]
fn rejects_multi_node_cycles_and_missing_dependencies() {
    let mut missing = Dag::default();
    missing.add_task(task("a", 1, 0, &["ghost"])).unwrap();
    assert_eq!(
        missing.validate(),
        Err(GraphError::MissingDependency {
            task: "a".to_string(),
            missing: "ghost".to_string(),
        })
    );

    let mut cycle = Dag::default();
    cycle.add_task(task("a", 1, 0, &["c"])).unwrap();
    cycle.add_task(task("b", 1, 0, &["a"])).unwrap();
    cycle.add_task(task("c", 1, 0, &["b"])).unwrap();
    assert_eq!(cycle.validate(), Err(GraphError::CycleDetected));
}

#[test]
fn ready_queue_orders_by_priority_then_lexicographical_id() {
    let mut dag = Dag::default();
    dag.add_task(task("zeta", 5, 0, &[])).unwrap();
    dag.add_task(task("alpha", 5, 0, &[])).unwrap();
    dag.add_task(task("urgent", 10, 0, &[])).unwrap();
    dag.add_task(task("beta", 5, 0, &[])).unwrap();

    let mut sched = Scheduler::new(dag).unwrap();
    let order: Vec<String> = std::iter::from_fn(|| sched.next_task()).collect();
    assert_eq!(order, vec!["urgent", "alpha", "beta", "zeta"]);
}

#[test]
fn diamond_dag_unlocks_join_only_after_all_parents_succeed() {
    let mut dag = Dag::default();
    dag.add_task(task("root", 10, 0, &[])).unwrap();
    dag.add_task(task("left", 5, 0, &["root"])).unwrap();
    dag.add_task(task("right", 5, 0, &["root"])).unwrap();
    dag.add_task(task("join", 1, 0, &["left", "right"]))
        .unwrap();

    let mut sched = Scheduler::new(dag).unwrap();
    assert_eq!(sched.next_task().as_deref(), Some("root"));
    sched.report_success("root");

    assert_eq!(sched.next_task().as_deref(), Some("left"));
    sched.report_success("left");
    assert_eq!(sched.state("join"), Some(TaskState::Pending));

    assert_eq!(sched.next_task().as_deref(), Some("right"));
    sched.report_success("right");
    assert_eq!(sched.state("join"), Some(TaskState::Ready));

    assert_eq!(sched.next_task().as_deref(), Some("join"));
    sched.report_success("join");
    assert!(sched.is_complete());
}

#[test]
fn task_retries_up_to_max_retries_before_failing() {
    let mut dag = Dag::default();
    dag.add_task(task("flaky", 5, 2, &[])).unwrap();

    let mut sched = Scheduler::new(dag).unwrap();
    // Attempt 1 (initial) -> retry 1
    assert_eq!(sched.next_task().as_deref(), Some("flaky"));
    sched.report_failure("flaky");
    assert_eq!(sched.state("flaky"), Some(TaskState::Ready));
    assert_eq!(sched.attempts("flaky"), 1);

    // Attempt 2 (retry 1) -> retry 2
    assert_eq!(sched.next_task().as_deref(), Some("flaky"));
    sched.report_failure("flaky");
    assert_eq!(sched.state("flaky"), Some(TaskState::Ready));
    assert_eq!(sched.attempts("flaky"), 2);

    // Attempt 3 (retry 2) -> succeeds
    assert_eq!(sched.next_task().as_deref(), Some("flaky"));
    sched.report_success("flaky");
    assert_eq!(sched.state("flaky"), Some(TaskState::Succeeded));
    assert_eq!(sched.attempts("flaky"), 3);
}

#[test]
fn exhausted_failure_transitively_cancels_all_downstream_dependents() {
    let mut dag = Dag::default();
    dag.add_task(task("build", 10, 1, &[])).unwrap();
    dag.add_task(task("test", 5, 0, &["build"])).unwrap();
    dag.add_task(task("deploy", 1, 0, &["test"])).unwrap();
    dag.add_task(task("docs", 2, 0, &[])).unwrap();

    let mut sched = Scheduler::new(dag).unwrap();
    assert_eq!(sched.next_task().as_deref(), Some("build"));
    sched.report_failure("build"); // retry 1
    assert_eq!(sched.next_task().as_deref(), Some("build"));
    sched.report_failure("build"); // exhausted

    assert_eq!(sched.state("build"), Some(TaskState::Failed));
    assert_eq!(sched.state("test"), Some(TaskState::Cancelled));
    assert_eq!(sched.state("deploy"), Some(TaskState::Cancelled));
    assert_eq!(sched.state("docs"), Some(TaskState::Ready));

    assert_eq!(sched.next_task().as_deref(), Some("docs"));
    sched.report_success("docs");
    assert!(sched.is_complete());
}
