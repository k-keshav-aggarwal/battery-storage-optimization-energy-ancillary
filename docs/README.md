# Software Engineering & System Design Documentation (`UCS503` / `PSC292`)

**Project:** *Anomaly-Aware Battery Energy Arbitrage Using Recurrent Autoencoders and Q-Learning*  
**Domain:** AI-Enabled Cyber-Physical Wholesale Electricity Storage & Telemetry Defense  
**Backing Codebase:** [`src/`](../src/), [`scripts/`](../scripts/), [`tests/`](../tests/), [`artifacts_v3/`](../artifacts_v3/), [`paper/FINAL.tex`](../paper/FINAL.tex)

---

## Deliverables Index

| Document | Course Coverage & Key Artifacts |
|---|---|
| **[01. Process Model & Agile Backlog](01_Process_Model_and_Agile_Backlog.md)** | Evolution from `archives/` notebooks to engineered `src/`, domain classification, Hybrid **Scrum + V-Model** justification, Scrum governance, 5-Sprint Backlog, and 8 **INVEST User Stories** (`Card / Conversation / Confirmation`). |
| **[02. Software Requirements Specification (SRS)](02_Software_Requirements_Specification.md)** | 7-Step Requirements Engineering workflow, **QFD** prioritization (`Normal / Expected / Exciting`), 16 Functional (`FR`), 5 Domain (`DR`), and all 9 verifiable Non-Functional Requirement (`NFR`) categories (`Access Security` to `Modifiability`), trade-offs, validation checklist, and full **RTM**. |
| **[03. Process & Data Modeling (DFDs & PSPEC)](03_Process_and_Data_Modeling_DFDs.md)** | Entity–Relationship schema, Data Dictionary (`D1`–`D5`), **Level-0 Context DFD**, **Level-1 System DFD**, **Level-2 Subsystem Decompositions**, Input/Output Balancing matrix, Rules `A–T` audit, and Process Specifications (`PSPEC`). |
| **[04. UML Analysis & Design Models](04_UML_Analysis_and_Design_Models.md)** | All 4 Actor categories, **Use Case Diagram** (`<<includes>>` / `<<extends>>` arrow direction compliant) & `AA/SR/SA` templates, **Activity & Swimlane Diagram** (`UML2` decision/merge, Fork/Join), CRC Cards, **Class & Package Diagram**, **Sequence & Collaboration Diagrams** (`1..9` matched numbering), **State Chart**, and **Component (Lollipop/Socket) & Deployment** diagrams. |
| **[05. Function Points & Project Planning](05_Function_Points_and_Project_Planning.md)** | Full **Albrecht Function Point Analysis** (`UFP = 226`, `sum Fi = 46`, `CAF = 1.11`, **Adjusted FP = 251**), measured codebase metrics (`3,097 SLOC` / `3,845 LOC`), `COCOMO` effort (`7.87`–`10.64 PM`), **WBS**, **PERT/CPM** critical path (`12.92 ± 0.63 weeks`), and Risk Register. |
| **[06. Test Plan & V-Model Verification Report](06_Test_Plan_and_Verification_Report.md)** | V-Model mapping, white-box causality invariants, black-box EP/BVA boundary specs, `TC-01`–`TC-16` traceability matrix, `10/10` unit test pass report, and IEEE build verification. |

---

## Visual Diagrams Gallery ([`docs/diagrams/`](diagrams/))

Generated reproducibly from [`scripts/generate_course_diagrams.py`](../scripts/generate_course_diagrams.py):

- [Context Diagram (Level-0 DFD)](diagrams/dfd_level0_context.png)
- [Level-1 Data Flow Diagram](diagrams/dfd_level1_system.png)
- [Level-2 Decomposition (Processes 2.0 & 4.0)](diagrams/dfd_level2_defense_dispatch.png)
- [UML Use Case Diagram](diagrams/uml_usecase.png)
- [UML Activity & Swimlane Diagram](diagrams/uml_activity_swimlane.png)
- [UML Class & Package Diagram](diagrams/uml_class_package.png)
- [UML Sequence & Collaboration Diagrams](diagrams/uml_sequence_collab.png)
- [UML State Chart Diagram](diagrams/uml_statechart.png)
- [UML Component & Deployment Diagrams](diagrams/uml_component_deployment.png)
