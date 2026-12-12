import DocumentsPage from "./pages/Documents";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  Bell,
  CheckCircle2,
  ChevronDown,
  FileText,
  GitCompareArrows,
  LayoutDashboard,
  MessageSquare,
  Plus,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from "lucide-react";

import {
  BrowserRouter,
  Link,
  NavLink,
  Route,
  Routes,
  useLocation,
} from "react-router-dom";

import "./App.css";

const navigation = [
  {
    title: "WORKSPACE",
    items: [
      { label: "Overview", path: "/", icon: LayoutDashboard },
      { label: "Documents", path: "/documents", icon: FileText },
      { label: "RAG Playground", path: "/playground", icon: MessageSquare },
      { label: "Version Comparison", path: "/versions", icon: GitCompareArrows },
    ],
  },
  {
    title: "RELIABILITY",
    items: [
      { label: "Evaluations", path: "/evaluations", icon: BarChart3 },
    ],
  },
];

const pageTitles: Record<string, string> = {
  "/": "Overview",
  "/documents": "Documents",
  "/playground": "RAG Playground",
  "/versions": "Version Comparison",
  "/evaluations": "Evaluations",
  "/settings": "Settings",
};

function Sidebar() {
  return (
    <aside className="sidebar">
      <Link to="/" className="brand">
        <div className="brand-icon">
          <ShieldCheck size={23} />
        </div>
        <div>
          <div className="brand-name">PolicyLens</div>
          <div className="brand-caption">RAG reliability platform</div>
        </div>
      </Link>

      <div className="workspace-switcher">
        <div className="workspace-avatar">P</div>
        <div className="workspace-details">
          <span className="workspace-label">Workspace</span>
          <span className="workspace-name">Personal workspace</span>
        </div>
        <ChevronDown size={16} className="muted-icon" />
      </div>

      <nav className="sidebar-navigation">
        {navigation.map((group) => (
          <div className="nav-group" key={group.title}>
            <div className="nav-group-title">{group.title}</div>

            {group.items.map((item) => {
              const Icon = item.icon;

              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === "/"}
                  className={({ isActive }) =>
                    `nav-link ${isActive ? "active" : ""}`
                  }
                >
                  <Icon size={18} strokeWidth={1.8} />
                  <span>{item.label}</span>
                  {item.path === "/evaluations" && (
                    <span className="nav-new">CORE</span>
                  )}
                </NavLink>
              );
            })}
          </div>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <div className="sidebar-help">
          <div className="help-icon">
            <Sparkles size={17} />
          </div>
          <div>
            <strong>Building reliable RAG</strong>
            <p>Evaluate evidence, not just answers.</p>
          </div>
        </div>

        <NavLink
          to="/settings"
          className={({ isActive }) =>
            `nav-link settings-link ${isActive ? "active" : ""}`
          }
        >
          <Settings size={18} />
          <span>Settings</span>
        </NavLink>

        <div className="profile">
          <div className="profile-avatar">PL</div>
          <div className="profile-details">
            <strong>PolicyLens User</strong>
            <span>Local workspace</span>
          </div>
          <ChevronDown size={16} className="muted-icon" />
        </div>
      </div>
    </aside>
  );
}

function Topbar() {
  const location = useLocation();
  const title = pageTitles[location.pathname] ?? "Workspace";

  return (
    <header className="topbar">
      <div className="breadcrumb">
        <span>Workspace</span>
        <span className="breadcrumb-divider">/</span>
        <strong>{title}</strong>
      </div>

      <div className="topbar-actions">
        <div className="environment-tag">
          <span className="environment-dot" />
          LOCAL ENVIRONMENT
        </div>

        <button className="icon-button" aria-label="Search coming soon">
          <Search size={19} />
        </button>

        <button className="icon-button" aria-label="Notifications coming soon">
          <Bell size={19} />
        </button>
      </div>
    </header>
  );
}

const metrics = [
  {
    label: "Documents",
    value: "—",
    description: "Connected to API soon",
    icon: FileText,
  },
  {
    label: "Document versions",
    value: "—",
    description: "Version tracking",
    icon: GitCompareArrows,
  },
  {
    label: "Benchmark runs",
    value: "—",
    description: "Evaluation history",
    icon: Activity,
  },
  {
    label: "Reliability score",
    value: "—",
    description: "Calculated from evaluations",
    icon: ShieldCheck,
  },
];

function Dashboard() {
  return (
    <div className="dashboard">
      <section className="welcome-section">
        <div className="welcome-content">
          <div className="eyebrow">
            <Sparkles size={14} />
            RAG RELIABILITY WORKSPACE
          </div>

          <h1>Understand what your RAG system actually knows.</h1>

          <p>
            Manage evolving documents, explore retrieved evidence, and evaluate
            whether AI-generated answers are supported by reliable sources.
          </p>

          <div className="welcome-actions">
            <Link to="/documents" className="primary-button">
              <Plus size={17} />
              Add a document
            </Link>

            <Link to="/evaluations" className="secondary-button">
              Explore evaluations
              <ArrowUpRight size={16} />
            </Link>
          </div>
        </div>

        <div className="welcome-visual" aria-hidden="true">
          <div className="visual-orbit orbit-one" />
          <div className="visual-orbit orbit-two" />
          <div className="visual-core">
            <ShieldCheck size={54} strokeWidth={1.3} />
          </div>
          <div className="floating-card floating-card-top">
            <CheckCircle2 size={16} />
            Evidence
          </div>
          <div className="floating-card floating-card-bottom">
            <Activity size={16} />
            Reliability
          </div>
        </div>
      </section>

      <div className="section-heading">
        <div>
          <h2>Workspace overview</h2>
          <p>Your PolicyLens activity at a glance.</p>
        </div>
        <span className="data-note">Live data integration pending</span>
      </div>

      <section className="metrics-grid">
        {metrics.map((metric) => {
          const Icon = metric.icon;

          return (
            <article className="metric-card" key={metric.label}>
              <div className="metric-top">
                <span className="metric-label">{metric.label}</span>
                <div className="metric-icon">
                  <Icon size={19} />
                </div>
              </div>

              <div className="metric-value">{metric.value}</div>
              <div className="metric-description">{metric.description}</div>
            </article>
          );
        })}
      </section>

      <div className="dashboard-columns">
        <section className="panel activity-panel">
          <div className="panel-heading">
            <div>
              <h2>Recent activity</h2>
              <p>Your latest document and evaluation activity.</p>
            </div>
            <Activity size={19} className="panel-heading-icon" />
          </div>

          <div className="empty-state">
            <div className="empty-icon">
              <FileText size={25} />
            </div>
            <h3>No activity yet</h3>
            <p>
              Your document uploads, processing history and benchmark runs
              will appear here.
            </p>
            <Link to="/documents" className="text-link">
              Get started with documents <ArrowUpRight size={15} />
            </Link>
          </div>
        </section>

        <section className="panel quick-actions-panel">
          <div className="panel-heading">
            <div>
              <h2>Quick actions</h2>
              <p>Jump into your workflow.</p>
            </div>
          </div>

          <div className="quick-actions">
            <Link to="/documents" className="quick-action">
              <div className="quick-action-icon blue">
                <UploadCloud size={20} />
              </div>
              <div className="quick-action-text">
                <strong>Upload documents</strong>
                <span>Add PDFs and manage revisions.</span>
              </div>
              <ArrowUpRight size={17} className="quick-arrow" />
            </Link>

            <Link to="/playground" className="quick-action">
              <div className="quick-action-icon purple">
                <MessageSquare size={20} />
              </div>
              <div className="quick-action-text">
                <strong>Ask your documents</strong>
                <span>Explore answers and supporting sources.</span>
              </div>
              <ArrowUpRight size={17} className="quick-arrow" />
            </Link>

            <Link to="/versions" className="quick-action">
              <div className="quick-action-icon amber">
                <GitCompareArrows size={20} />
              </div>
              <div className="quick-action-text">
                <strong>Compare versions</strong>
                <span>Inspect changes across revisions.</span>
              </div>
              <ArrowUpRight size={17} className="quick-arrow" />
            </Link>

            <Link to="/evaluations" className="quick-action">
              <div className="quick-action-icon green">
                <BarChart3 size={20} />
              </div>
              <div className="quick-action-text">
                <strong>Run evaluations</strong>
                <span>Measure retrieval and answer quality.</span>
              </div>
              <ArrowUpRight size={17} className="quick-arrow" />
            </Link>
          </div>
        </section>
      </div>
    </div>
  );
}

type PlaceholderProps = {
  title: string;
  description: string;
  icon: typeof FileText;
  endpoint: string;
};

function PlaceholderPage({
  title,
  description,
  icon: Icon,
  endpoint,
}: PlaceholderProps) {
  return (
    <section className="placeholder-page">
      <div className="placeholder-icon">
        <Icon size={30} />
      </div>
      <div className="eyebrow placeholder-eyebrow">POLICYLENS WORKSPACE</div>
      <h1>{title}</h1>
      <p>{description}</p>

      <div className="development-card">
        <div className="development-card-heading">
          <CheckCircle2 size={18} />
          Existing backend capability identified
        </div>
        <span>API endpoint</span>
        <code>{endpoint}</code>
        <p>
          This screen is part of the frontend foundation. We'll connect the
          interface to the FastAPI backend in the next implementation step.
        </p>
      </div>

      <Link to="/" className="text-link">
        <ArrowUpRight size={15} />
        Return to overview
      </Link>
    </section>
  );
}

function WorkspaceLayout() {
  return (
    <div className="app-shell">
      <Sidebar />

      <div className="main-area">
        <Topbar />

        <main className="main-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />

            <Route
              path="/documents"
              element={<DocumentsPage />}
            />
            
            <Route
              path="/playground"
              element={
                <PlaceholderPage
                  title="RAG Playground"
                  description="Ask questions against your documents and inspect the evidence behind every answer."
                  icon={MessageSquare}
                  endpoint="/api/v1/documents/ask"
                />
              }
            />

            <Route
              path="/versions"
              element={
                <PlaceholderPage
                  title="Version comparison"
                  description="Compare document revisions and understand how policy changes affect retrieved answers."
                  icon={GitCompareArrows}
                  endpoint="/api/v1/documents/compare-versions"
                />
              }
            />

            <Route
              path="/evaluations"
              element={
                <PlaceholderPage
                  title="Reliability evaluations"
                  description="Evaluate retrieval quality, temporal consistency, answer accuracy, and citation coverage."
                  icon={BarChart3}
                  endpoint="Evaluation CLI — API integration pending"
                />
              }
            />

            <Route
              path="/settings"
              element={
                <PlaceholderPage
                  title="Settings"
                  description="Workspace and application configuration."
                  icon={Settings}
                  endpoint="Frontend settings — coming later"
                />
              }
            />
          </Routes>
        </main>
      </div>
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <WorkspaceLayout />
    </BrowserRouter>
  );
}

export default App;
