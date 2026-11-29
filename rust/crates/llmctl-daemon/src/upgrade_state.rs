//! Install journal states. The stored strings are also part of the agent protocol.
use llmctl_client::wire::OpStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageStatus {
    Validated,
    Promoting,
    Promoted,
    RollingBack,
    RolledBack,
    Failed,
    Superseded,
    Discarded,
}

impl StageStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Validated => "validated",
            Self::Promoting => "promoting",
            Self::Promoted => "promoted",
            Self::RollingBack => "rolling_back",
            Self::RolledBack => "rolled_back",
            Self::Failed => "failed",
            Self::Superseded => "superseded",
            Self::Discarded => "discarded",
        }
    }

    pub fn from_record(status: &str) -> Option<Self> {
        use StageStatus::*;
        [
            Validated,
            Promoting,
            Promoted,
            RollingBack,
            RolledBack,
            Failed,
            Superseded,
            Discarded,
        ]
        .into_iter()
        .find(|s| s.as_str() == status)
    }

    pub fn keeps_install(status: &str) -> bool {
        // An older daemon cannot decide that a newer, unfamiliar state is disposable.
        !matches!(
            Self::from_record(status),
            Some(Self::RolledBack | Self::Failed | Self::Superseded | Self::Discarded)
        )
    }

    pub fn settle(self, operation: OpStatus, restored: bool) -> Option<Self> {
        if !operation.is_terminal() {
            return None;
        }
        match (self, operation) {
            (Self::Promoting, OpStatus::Succeeded) => Some(Self::Promoted),
            (Self::RollingBack, OpStatus::Succeeded) => Some(Self::RolledBack),
            (Self::RollingBack, _) if restored => Some(Self::Promoted),
            (Self::RollingBack | Self::Promoting, _) => Some(Self::Failed),
            _ => None,
        }
    }
}
